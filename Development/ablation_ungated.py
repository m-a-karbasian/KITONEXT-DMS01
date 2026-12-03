"""Safety-gate ablation: gated vs ungated self-calibration on identical held-out streams.

Uses the saved fold models in Testing & Results/Final/models (trained without the
held-out driver). Arms share the model, thresholds, population reference, bound and
rate; only the safety gate differs. The ungated calibrator updates on every frame with
a full window (no streak, margin, warning, sustained-risk or rollback checks). Labels
are attached only for scoring.

Scenarios: D01 (each held-out driver, clean), D02 (cold start at each drowsy run of at
least 30 frames), D04 (all drowsy runs of a driver back to back, calibrator persists).

Run: .\\.python311\\tools\\python.exe Development/ablation_ungated.py [--final DIR] [--output DIR]
"""
import argparse
import json
import tempfile
from pathlib import Path
from statistics import mean

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from dms_system import SCALES, Corpus, replay
from scenarios import MIN_RUN, TAIL, build, drowsy_runs, thirds
from score_replay import PREPARED, metrics, read_csv
from train_baselines import RESULTS, write_rows

# name: (bound, rate, gated)
ARMS = {
    "fixed": (0.0, 0.0, True),
    "gated_0.05": (0.05, 0.005, True),      # the pre-specified adaptive arm (forced_on)
    "ungated_0.05": (0.05, 0.005, False),
    "gated_0.15": (0.15, 0.02, True),       # widest candidate in the selection grid
    "ungated_0.15": (0.15, 0.02, False),
}
TRACE = dict(driver="005", sequence=22, start_frame=249)   # D02 spotlight used for the figure


class Fold:
    def __init__(self, path):
        b = joblib.load(path)
        self.window, self.fallback = b["window_model"], b["fallback_model"]
        self.wthr, self.fthr, self.prior = b["window_threshold"], b["fallback_threshold"], b["prior"]

    def run(self, stream):
        idx = np.arange(len(stream.new))
        probs, _ = Corpus.tables(stream, idx, self.window, self.fallback)
        thr = np.where(stream.ready, self.wthr, self.fthr)
        return {arm: replay(stream, idx, probs, thr, self.prior, b, r, gated=g) for arm, (b, r, g) in ARMS.items()}


def late_recall(warn, runs):
    """Pooled warning rate over the last third of each run (same rule as score_replay)."""
    tail = [warn[i] for a, b in runs for i in range(b - (b - a) // 3, b)]
    return float(np.mean(tail)) if tail else None


def summarize(truth, records, runs):
    warn = np.array([r["warning"] for r in records])
    m = metrics([(int(t), int(w), float(r["probability"])) for t, w, r in zip(truth, warn, records)])
    scale = np.array([r["scale"] for r in records])
    updated = np.array([r["reason"].startswith("reference updated") for r in records])
    return dict(recall=m["recall"], fpr=m["fpr"], macro_f1=m["macro_f1"], auroc=m["auroc"],
                late_recall=late_recall(warn, runs), updates=int(updated.sum()),
                updates_on_drowsy=int((updated & (np.asarray(truth) == 1)).sum()),
                rollbacks=sum(r["adaptation_status"] == "rolled_back" for r in records),
                mean_scale=float(scale.mean()), min_scale=float(scale.min()), max_scale=float(scale.max()))


def run(final, out):
    index = list(read_csv(PREPARED / "frame_index.csv"))
    ear_by_row = {int(r["row_id"]): float(r["ear"]) for r in read_csv(PREPARED / "features.csv")}
    folds = {r["driver_id"]: r["fold"] for r in read_csv(PREPARED / "driver_folds.csv") if r["role"] == "test"}
    reference = {name: {int(r["row_id"]): r for r in read_csv(final / f"{name}_predictions.csv")}
                 for name in ("fixed", "forced_on")}
    d01, d02, d04, trace_rows = [], [], [], []

    for driver, fold_id in sorted(folds.items(), key=lambda t: t[1]):
        fold = Fold(final / "models" / f"fold_{fold_id}.joblib")
        rows = [r for r in index if r["driver_id"] == driver]
        ear = np.array([ear_by_row[int(r["row_id"])] for r in rows])
        truth = np.array([int(r["label"]) for r in rows])
        seq = np.array([int(r["sequence_id"]) for r in rows])
        new = np.r_[True, seq[1:] != seq[:-1]]
        gap = np.array([int(r["gap_before"]) > 0 for r in rows]) & ~new
        runs = drowsy_runs(rows)

        # D01: full held-out stream. The gated and fixed arms must equal the Final replay.
        result = fold.run(build(ear, new, gap))
        for arm, name in (("fixed", "fixed"), ("gated_0.05", "forced_on")):
            ref = [reference[name][int(r["row_id"])] for r in rows]
            bad = sum(a["warning"] != int(b["warning"]) or abs(a["probability"] - float(b["probability"])) > 1e-9
                      for a, b in zip(result[arm], ref))
            if bad:
                raise AssertionError(f"{arm} differs from Final for driver {driver}: {bad} frames")
        for arm, records in result.items():
            d01.append(dict(driver=driver, arm=arm, **summarize(truth, records, runs)))

        # D02: independent cold start at each qualifying drowsy run.
        for a, b in runs:
            stop = min(len(rows), b + TAIL)
            if new[a + 1:stop].any():
                stop = a + 1 + int(np.argmax(new[a + 1:stop]))
            s_new = np.zeros(stop - a, bool)
            s_new[0] = True
            res = fold.run(build(ear[a:stop], s_new, gap[a:stop] & ~s_new))
            length = b - a
            for arm, records in res.items():
                warn = np.array([r["warning"] for r in records[:length]])
                upd = sum(r["reason"].startswith("reference updated") for r in records[:length])
                d02.append(dict(driver=driver, arm=arm, sequence=int(seq[a]), start_frame=int(rows[a]["frame"]),
                                length=length, run_recall=float(warn.mean()),
                                last_third_recall=float(thirds(warn)[2].mean()),
                                updates_during_drowsy=upd, scale_at_run_end=records[length - 1]["scale"],
                                reference_at_run_end=records[length - 1]["reference"]))
            if driver == TRACE["driver"] and seq[a] == TRACE["sequence"] and int(rows[a]["frame"]) == TRACE["start_frame"]:
                for i in range(length):
                    row = dict(frame=int(rows[a + i]["frame"]), t_s=i / 30, ear=float(ear[a + i]), label=int(truth[a + i]),
                               prior=fold.prior)
                    for arm in ("fixed", "gated_0.05", "ungated_0.15", "gated_0.15", "ungated_0.05"):
                        r = res[arm][i]
                        row.update({f"{arm}_probability": r["probability"], f"{arm}_warning": r["warning"],
                                    f"{arm}_scale": r["scale"], f"{arm}_reference": r["reference"]})
                    trace_rows.append(row)

        # D04: all qualifying drowsy runs back to back; calibrator state persists across them.
        parts = [np.arange(a, b) for a, b in runs]
        order = np.concatenate(parts)
        c_new = np.zeros(len(order), bool)
        c_new[0] = True
        c_gap = np.zeros(len(order), bool)
        c_gap[np.cumsum([len(p) for p in parts])[:-1]] = True
        res = fold.run(build(ear[order], c_new, c_gap))
        for arm, records in res.items():
            warn = np.array([r["warning"] for r in records])
            first, _, last = thirds(warn)
            sc = [r["scale"] for r in records]
            d04.append(dict(driver=driver, arm=arm, runs=len(parts), frames=len(order),
                            first_third_recall=float(first.mean()), last_third_recall=float(last.mean()),
                            recall=float(warn.mean()), updates=sum(r["reason"].startswith("reference updated") for r in records),
                            rollbacks=sum(r["adaptation_status"] == "rolled_back" for r in records),
                            final_scale=sc[-1], min_scale=min(sc), max_scale=max(sc)))
        print(f"driver {driver}: D01, D02 ({len(runs)} runs), D04 done", flush=True)

    # Equal-driver summary with unsafe adaptation relative to the fixed arm.
    summary = []
    for arm in ARMS:
        row = dict(arm=arm, bound=ARMS[arm][0], rate=ARMS[arm][1], gated=ARMS[arm][2])
        g = [r for r in d01 if r["arm"] == arm]
        f = {r["driver"]: r for r in d01 if r["arm"] == "fixed"}
        for k in ("recall", "fpr", "macro_f1", "auroc", "late_recall"):
            row[f"d01_{k}"] = mean(r[k] for r in g)
        row["d01_unsafe_pp"] = 100 * mean(f[r["driver"]]["late_recall"] - r["late_recall"] for r in g)
        row["d01_updates_on_drowsy"] = sum(r["updates_on_drowsy"] for r in g)
        row["d01_rollbacks"] = sum(r["rollbacks"] for r in g)
        for name, rows_ in (("d02", d02), ("d04", d04)):
            arm_rows = [r for r in rows_ if r["arm"] == arm]
            fixed_rows = [r for r in rows_ if r["arm"] == "fixed"]
            drivers = sorted({r["driver"] for r in arm_rows})
            per = lambda rs, key: mean(mean(r[key] for r in rs if r["driver"] == d) for d in drivers)
            key = "run_recall" if name == "d02" else "recall"
            row[f"{name}_recall"] = per(arm_rows, key)
            row[f"{name}_last_third_recall"] = per(arm_rows, "last_third_recall")
            row[f"{name}_unsafe_pp"] = 100 * (per(fixed_rows, "last_third_recall") - per(arm_rows, "last_third_recall"))
            row[f"{name}_updates"] = sum(r["updates_during_drowsy" if name == "d02" else "updates"] for r in arm_rows)
        summary.append(row)

    write_rows(out / "d01_per_driver.csv", d01)
    write_rows(out / "d02_cold_start.csv", d02)
    write_rows(out / "d04_repeated.csv", d04)
    write_rows(out / "summary.csv", summary)
    write_rows(out / "trace_d02_seq22.csv", trace_rows)
    (out / "config.json").write_text(json.dumps(dict(arms=ARMS, min_run=MIN_RUN, cold_start_tail=TAIL, trace=TRACE,
                                                     final=str(final.name),
                                                     note="Unsafe adaptation = fixed minus arm last-third recall; "
                                                          "D02/D04 averaged per driver first, then across drivers."),
                                                indent=2), encoding="utf-8")
    print(f"{'arm':14} {'D01 rec':>8} {'FPR':>7} {'mF1':>7} {'unsafe':>8} | {'D02 rec':>8} {'unsafe':>8} | "
          f"{'D04 last':>8} {'unsafe':>8} | drowsy upd")
    for r in summary:
        print(f"{r['arm']:14} {r['d01_recall']:8.4f} {r['d01_fpr']:7.4f} {r['d01_macro_f1']:7.4f} {r['d01_unsafe_pp']:+8.2f} | "
              f"{r['d02_recall']:8.4f} {r['d02_unsafe_pp']:+8.2f} | {r['d04_last_third_recall']:8.4f} {r['d04_unsafe_pp']:+8.2f} | "
              f"{r['d01_updates_on_drowsy']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final", type=Path, default=RESULTS / "Final")
    parser.add_argument("--output", type=Path, default=RESULTS / "Ablation_Ungated")
    args = parser.parse_args()
    dest = args.output.resolve()
    if dest.exists():
        parser.error("Choose an unused --output directory")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp, threadpool_limits(limits=1):
        stage = Path(temp) / "results"
        stage.mkdir()
        run(args.final.resolve(), stage)
        stage.rename(dest)
