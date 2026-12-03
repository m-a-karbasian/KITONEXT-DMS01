"""Scenarios D05 (sudden driver switch), D06 (return of the previous driver) and D09
(limited training data), using the same model, threshold tuning, population-reference
and online loop as dms_system.py.

D05 / D06: for every pair {A, B}, new models are trained on the other two drivers only
(both replayed drivers excluded from fitting and tuning). The stream A1 -> B -> A2 is
replayed with the calibrator state carried through and no driver identity given; A1 and
A2 are the first and second halves of A's recordings. Window history and warnings
restart at every recording boundary, as everywhere else. Each segment is compared with
the same segment replayed alone from a fresh start:
  D05 switch cost  = macro F1 (B alone)  - macro F1 (B after A1)
  D06 forgetting   = macro F1 (A2 alone) - macro F1 (A2 after A1 and B)
The fixed arm carries no state across recordings, so both must be exactly 0.

D09: in each outer fold, one contiguous block per development recording is kept
(25%, 50%, and a 100% sanity run), placed at a seeded random offset without looking at
labels. Features are rebuilt inside each block, then thresholds and the population
reference are re-tuned on the reduced data with the usual nested inner splits, and the
held-out driver is replayed in full. The 100% run must reproduce Testing & Results/Final.

Run: .\\.python311\\tools\\python.exe Development/scenarios_extra.py [--output DIR] [--skip-d09]
"""
import argparse
import json
import math
import tempfile
import time
from pathlib import Path
from statistics import mean

import numpy as np
from threadpoolctl import threadpool_limits

from check_environment import make_baselines
from dms_system import FORCED, Corpus, rates, replay
from scenarios import build
from score_replay import PREPARED, metrics, read_csv
from train_baselines import RESULTS, tune, write_rows

SEED = 2026
ARMS = {"fixed": (0.0, 0.0, True), "gated_0.05": (*FORCED, True), "ungated_0.05": (*FORCED, False)}
FRACTIONS = (1.0, 0.5, 0.25)


class Data:
    """Per-driver recordings as raw EAR, labels and gap flags (no features)."""

    def __init__(self):
        index = list(read_csv(PREPARED / "frame_index.csv"))
        ear = {int(r["row_id"]): float(r["ear"]) for r in read_csv(PREPARED / "features.csv")}
        self.recordings = {}
        for r in index:
            rec = self.recordings.setdefault(r["driver_id"], {}).setdefault(int(r["sequence_id"]), dict(ear=[], label=[], gap=[]))
            rec["ear"].append(ear[int(r["row_id"])])
            rec["label"].append(int(r["label"]))
            rec["gap"].append(int(r["gap_before"]) > 0)
        self.drivers = sorted(self.recordings)

    def stream(self, parts):
        """parts: list of (driver, sequence, start, stop). Concatenate as one stream.
        History restarts at every part (gap flag); only the first frame starts a new
        calibrator state."""
        ear, label, gap = [], [], []
        for k, (d, s, a, b) in enumerate(parts):
            rec = self.recordings[d][s]
            ear += rec["ear"][a:b]
            label += rec["label"][a:b]
            g = list(rec["gap"][a:b])
            g[0] = True
            gap += g
        new = np.zeros(len(ear), bool)
        new[0] = True
        st = build(np.array(ear), new, np.array(gap) & ~new)
        st.y = np.array(label)
        return st

    def whole(self, driver, sequences=None):
        seqs = sorted(self.recordings[driver]) if sequences is None else sequences
        return [(driver, s, 0, len(self.recordings[driver][s]["ear"])) for s in seqs]

    def independent(self, parts):
        """Each part is its own recording: history and calibrator restart (main-pipeline convention)."""
        return _concat([self.stream([p]) for p in parts])


class Pack:
    """Models, thresholds and population reference fitted on a set of training streams."""

    def __init__(self, streams):
        drivers = sorted(streams)
        lab = np.concatenate([[d] * len(streams[d].y) for d in drivers])
        x = np.vstack([streams[d].x for d in drivers])
        w = np.vstack([streams[d].w for d in drivers])
        y = np.concatenate([streams[d].y for d in drivers])
        ready = np.concatenate([streams[d].ready for d in drivers])
        inner = [(tuple(o for o in drivers if o != v), v) for v in drivers]
        forest = make_baselines()["forest"]
        self.wthr = tune(forest, w[ready], y[ready], lab[ready], inner)[2]
        self.fthr = tune(forest, x, y, lab, inner)[2]
        values = []
        for held in drivers:   # cross-fitted, gate-accepted open-eye statistics (as in dms_system)
            m = lab != held
            win, fb = self._fit(w, x, y, ready, m)
            st = streams[held]
            idx = np.arange(len(st.y))
            prob = Corpus.tables(st, idx, win, fb, scales=[1.0])[0][0]
            values += Corpus.eligible_statistics(st, idx, prob, np.where(st.ready, self.wthr, self.fthr))
        self.prior = float(np.mean(values))
        self.window, self.fallback = self._fit(w, x, y, ready, np.ones(len(y), bool))
        self.drivers = drivers

    @staticmethod
    def _fit(w, x, y, ready, mask):
        window = make_baselines()["forest"].fit(w[mask & ready], y[mask & ready])
        fallback = make_baselines()["forest"].fit(x[mask], y[mask])
        return window, fallback

    def replay(self, st):
        idx = np.arange(len(st.y))
        probs, _ = Corpus.tables(st, idx, self.window, self.fallback)
        thr = np.where(st.ready, self.wthr, self.fthr)
        return {arm: replay(st, idx, probs, thr, self.prior, b, r, gated=g) for arm, (b, r, g) in ARMS.items()}


def diff_pp(a, b):
    return None if a is None or b is None else 100 * (a - b)


def avg(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def segment(truth, records):
    warn = [r["warning"] for r in records]
    m = metrics([(int(t), int(w), float(r["probability"])) for t, w, r in zip(truth, warn, records)])
    return dict(recall=m["recall"], fpr=m["fpr"], macro_f1=m["macro_f1"],
                mean_scale=float(np.mean([r["scale"] for r in records])),
                updates=sum(r["reason"].startswith("reference updated") for r in records))


def run_switch(data, out):
    pairs = [(a, b) for i, a in enumerate(data.drivers) for b in data.drivers[i + 1:]]
    rows, models = [], []
    for a_drv, b_drv in pairs:
        train = [d for d in data.drivers if d not in (a_drv, b_drv)]
        if a_drv in train or b_drv in train or len(train) != 2:
            raise AssertionError("Replayed drivers must be excluded from training")
        pack = Pack({d: data.independent(data.whole(d)) for d in train})
        models.append(dict(pair=f"{a_drv}+{b_drv}", train=",".join(pack.drivers), window_threshold=pack.wthr,
                           fallback_threshold=pack.fthr, prior=pack.prior))
        for a, b in ((a_drv, b_drv), (b_drv, a_drv)):
            seqs = sorted(data.recordings[a])
            half = max(1, len(seqs) // 2)
            a1, a2 = data.whole(a, seqs[:half]), data.whole(a, seqs[half:])
            whole = data.stream(a1 + data.whole(b) + a2)
            n1 = sum(p[3] - p[2] for p in a1)
            n2 = sum(p[3] - p[2] for p in data.whole(b))
            alone_b, alone_a2 = data.stream(data.whole(b)), data.stream(a2)
            res, res_b, res_a2 = pack.replay(whole), pack.replay(alone_b), pack.replay(alone_a2)
            for arm in ARMS:
                rec = res[arm]
                seg_b_after = segment(whole.y[n1:n1 + n2], rec[n1:n1 + n2])
                seg_a2_after = segment(whole.y[n1 + n2:], rec[n1 + n2:])
                seg_b_alone = segment(alone_b.y, res_b[arm])
                seg_a2_alone = segment(alone_a2.y, res_a2[arm])
                row = dict(driver_a=a, driver_b=b, arm=arm, train=",".join(pack.drivers),
                           frames_a1=n1, frames_b=n2, frames_a2=len(whole.y) - n1 - n2,
                           scale_end_a1=rec[n1 - 1]["scale"], scale_end_b=rec[n1 + n2 - 1]["scale"],
                           scale_end_a2=rec[-1]["scale"],
                           rollbacks=sum(r["adaptation_status"] == "rolled_back" for r in rec))
                for name, seg in (("b_after_a1", seg_b_after), ("b_alone", seg_b_alone),
                                  ("a2_after_b", seg_a2_after), ("a2_alone", seg_a2_alone)):
                    row.update({f"{name}_{k}": v for k, v in seg.items()})
                row["d05_switch_cost_f1_pp"] = diff_pp(seg_b_alone["macro_f1"], seg_b_after["macro_f1"])
                row["d05_switch_cost_recall_pp"] = diff_pp(seg_b_alone["recall"], seg_b_after["recall"])
                row["d06_forgetting_f1_pp"] = diff_pp(seg_a2_alone["macro_f1"], seg_a2_after["macro_f1"])
                row["d06_forgetting_recall_pp"] = diff_pp(seg_a2_alone["recall"], seg_a2_after["recall"])
                if arm == "fixed":
                    same = all(x["warning"] == y["warning"] for x, y in zip(rec[n1:n1 + n2], res_b[arm])) and \
                        all(x["warning"] == y["warning"] for x, y in zip(rec[n1 + n2:], res_a2[arm]))
                    if not same:
                        raise AssertionError(f"Fixed arm must carry no state across the switch: {a}->{b}")
                rows.append(row)
        print(f"pair {a_drv}+{b_drv}: trained on {','.join(pack.drivers)} (thr {pack.wthr}/{pack.fthr}, prior {pack.prior:.4f})", flush=True)
    summary = []
    for arm in ARMS:
        g = [r for r in rows if r["arm"] == arm]
        s = dict(arm=arm, streams=len(g))
        for k in ("b_after_a1_macro_f1", "b_alone_macro_f1", "a2_after_b_macro_f1", "a2_alone_macro_f1",
                  "b_after_a1_recall", "a2_after_b_recall", "b_after_a1_fpr", "a2_after_b_fpr",
                  "d05_switch_cost_f1_pp", "d05_switch_cost_recall_pp", "d06_forgetting_f1_pp", "d06_forgetting_recall_pp",
                  "scale_end_a1", "scale_end_b", "rollbacks"):
            s[k] = avg(r[k] for r in g)
            s[f"{k}_n"] = sum(r[k] is not None for r in g)
        s["d06_worst_forgetting_f1_pp"] = max((r["d06_forgetting_f1_pp"] for r in g if r["d06_forgetting_f1_pp"] is not None), default=None)
        summary.append(s)
    write_rows(out / "D05_D06_streams.csv", rows)
    write_rows(out / "D05_D06_summary.csv", summary)
    write_rows(out / "D05_D06_pair_models.csv", models)
    for s in summary:
        print(f"  {s['arm']:13} B-after-A1 mF1 {s['b_after_a1_macro_f1']:.4f} | switch cost {s['d05_switch_cost_f1_pp']:+.2f} pp | "
              f"A2-after-B mF1 {s['a2_after_b_macro_f1']:.4f} (n={s['a2_after_b_macro_f1_n']}) | forgetting "
              f"{s['d06_forgetting_f1_pp']:+.2f} pp (worst {s['d06_worst_forgetting_f1_pp']:+.2f})", flush=True)


def run_limited(data, out):
    folds = {r["driver_id"]: r["fold"] for r in read_csv(PREPARED / "driver_folds.csv") if r["role"] == "test"}
    final = {r["held_out"]: r for r in read_csv(RESULTS / "Final" / "settings.csv")}
    rows = []
    for frac in FRACTIONS:
        for test, fold in sorted(folds.items(), key=lambda t: t[1]):
            t0 = time.perf_counter()
            dev = [d for d in data.drivers if d != test]
            rng = np.random.default_rng(SEED + 100 * int(fold) + int(frac * 100))
            streams, kept, total = {}, 0, 0
            for d in dev:
                parts = []
                for s in sorted(data.recordings[d]):
                    n = len(data.recordings[d][s]["ear"])
                    k = n if frac >= 1.0 else min(n, max(60, math.ceil(frac * n)))
                    start = 0 if k >= n else int(rng.integers(0, n - k + 1))
                    parts.append((d, s, start, start + k))
                    kept, total = kept + k, total + n
                streams[d] = data.independent(parts)   # each block is its own recording; features rebuilt inside it
            if test in dev or test in streams:
                raise AssertionError("Held-out driver in training data")
            pack = Pack(streams)
            held = data.independent(data.whole(test))
            res = pack.replay(held)
            for arm in ("fixed", "gated_0.05"):
                r = rates(held.y, [x["warning"] for x in res[arm]], held.reset)
                m = metrics([(int(t), x["warning"], float(x["probability"])) for t, x in zip(held.y, res[arm])])
                rows.append(dict(fraction=frac, fold=fold, held_out=test, arm=arm, kept_frames=kept, dev_frames=total,
                                 window_threshold=pack.wthr, fallback_threshold=pack.fthr, prior=pack.prior,
                                 recall=m["recall"], fpr=m["fpr"], macro_f1=m["macro_f1"], auroc=m["auroc"],
                                 false_episodes=r["false_runs"], seconds=time.perf_counter() - t0))
            if frac >= 1.0:
                ref = final[test]
                fixed = next(x for x in rows if x["fraction"] == frac and x["held_out"] == test and x["arm"] == "fixed")
                gated = next(x for x in rows if x["fraction"] == frac and x["held_out"] == test and x["arm"] == "gated_0.05")
                checks = [(pack.wthr, float(ref["window_threshold"])), (pack.fthr, float(ref["fallback_threshold"])),
                          (pack.prior, float(ref["prior"])), (fixed["recall"], float(ref["test_recall_fixed"])),
                          (fixed["fpr"], float(ref["test_fpr_fixed"])), (gated["recall"], float(ref["test_recall_forced"])),
                          (gated["fpr"], float(ref["test_fpr_forced"]))]
                if not all(np.isclose(a, b) for a, b in checks):
                    raise AssertionError(f"100% sanity run differs from Final for driver {test}: {checks}")
            print(f"D09 {int(frac * 100):3d}% fold {fold} ({test}): kept {kept}/{total} frames, "
                  f"fixed recall {rows[-2]['recall']:.4f} fpr {rows[-2]['fpr']:.4f}", flush=True)
    summary = []
    for frac in FRACTIONS:
        for arm in ("fixed", "gated_0.05"):
            g = [r for r in rows if r["fraction"] == frac and r["arm"] == arm]
            s = dict(fraction=frac, arm=arm, kept_share=mean(r["kept_frames"] / r["dev_frames"] for r in g))
            for k in ("recall", "fpr", "macro_f1", "auroc"):
                s[k] = mean(r[k] for r in g)
            s["false_episodes"] = sum(r["false_episodes"] for r in g)
            summary.append(s)
    for s in summary:
        full = next(x for x in summary if x["fraction"] == 1.0 and x["arm"] == s["arm"])
        for k in ("recall", "fpr", "macro_f1", "auroc"):
            s[f"{k}_change_pp"] = 100 * (s[k] - full[k])
    write_rows(out / "D09_limited.csv", rows)
    write_rows(out / "D09_summary.csv", summary)
    for s in summary:
        print(f"  {int(s['fraction'] * 100):3d}% {s['arm']:11} recall {s['recall']:.4f} fpr {s['fpr']:.4f} "
              f"mF1 {s['macro_f1']:.4f} ({s['macro_f1_change_pp']:+.2f} pp) auroc {s['auroc']:.4f}", flush=True)


def _concat(streams):
    """Join independently built recordings: each keeps its own history; the calibrator
    restarts at each recording (new flag), exactly as in the main replay."""
    from types import SimpleNamespace
    keys = ("x", "w", "ready", "stat", "new", "reset", "y")
    st = SimpleNamespace(**{k: np.concatenate([getattr(s, k) for s in streams]) for k in keys})
    return st


def main(out, skip_d09):
    data = Data()
    run_switch(data, out)
    if not skip_d09:
        run_limited(data, out)
    (out / "config.json").write_text(json.dumps(dict(
        seed=SEED, arms=ARMS, fractions=FRACTIONS,
        d05_d06="pairs {A,B}; models trained on the other two drivers; A1 = first half of A's recordings, "
                "A2 = second half; calibrator persists across the whole stream; history resets at recording boundaries",
        d09="one contiguous block per development recording at a seeded random offset (label-blind), "
            "minimum 60 frames; thresholds and reference re-tuned on the reduced data; 100% run reproduces Final"),
        indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=RESULTS / "Scenarios_Extra")
    parser.add_argument("--skip-d09", action="store_true")
    args = parser.parse_args()
    dest = args.output.resolve()
    if dest.exists():
        parser.error("Choose an unused --output directory")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp, threadpool_limits(limits=1):
        stage = Path(temp) / "results"
        stage.mkdir()
        main(stage, args.skip_d09)
        stage.rename(dest)
