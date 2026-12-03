"""DMS-01 test scenarios on held-out drivers with the final fold models.

Every scenario modifies the raw EAR stream first, then rebuilds causal features
(history resets at recording starts and gaps), and replays fixed (adaptation OFF)
and the pre-specified adaptive arm on identical input. Labels are attached only
for scoring. The unmodified stream is first checked against Testing & Results/Final.

Scenarios: D01 new driver (summary of the main replay), D02 drowsy cold start,
D03 gradual EAR drift, D04 long / repeated drowsiness, D07 EAR noise, D08 random
frame loss, D10 combined disturbances, D11 adaptation ON vs OFF (every scenario),
D12 high-uncertainty frames.

Run: .\\.python311\\tools\\python.exe Development/scenarios.py [--final DIR] [--output DIR]
"""
import argparse
import json
import tempfile
from collections import deque
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from dms_system import FORCED, SCALES, UNCERTAIN, WINDOW, Corpus, rates, replay, uncertainty
from score_replay import PREPARED, metrics, read_csv
from train_baselines import RESULTS, write_rows

SEED = 2026
NOISE = (0.01, 0.02, 0.04)          # EAR standard deviation (typical open-eye EAR ~0.25-0.30)
DROP = (0.05, 0.10, 0.20)           # share of frames removed at random
DRIFT = (-0.15, 0.15)               # linear EAR scale change from start to end of each recording
COMBINED = dict(drift=-0.10, noise=0.02, drop=0.10)
MIN_RUN = 30                        # drowsy run length used by D02 / D04
TAIL = 1800                         # D02: frames kept after the cold-started run (60 s)


def build(ear, new, gap):
    """Causal inputs identical to prepare_data.py and make_windows for any EAR stream."""
    n = len(ear)
    x, w = np.zeros((n, 4)), np.full((n, WINDOW), np.nan)
    history = deque(maxlen=WINDOW)
    reset = np.asarray(new, bool) | np.asarray(gap, bool)
    for i, value in enumerate(ear):
        if reset[i]:
            history.clear()
        previous = history[-1] if history else None
        history.append(float(value))
        values = list(history)
        short, long_ = values[-5:], values[-15:]
        x[i] = (value, value - previous if previous is not None else 0.0,
                sum(short) / len(short), sum(long_) / len(long_))
        if len(values) == WINDOW:
            w[i] = values
    ready = np.isfinite(w[:, 0])
    stat = np.full(n, np.nan)
    stat[ready] = np.percentile(w[ready], 80, axis=1)
    return SimpleNamespace(x=x, w=w, ready=ready, stat=stat, new=np.asarray(new, bool), reset=reset)


def tree_spread(model, inputs):
    total, square = np.zeros(len(inputs)), np.zeros(len(inputs))
    for tree in model.estimators_:
        p = tree.predict_proba(inputs)[:, 1]
        total += p
        square += p * p
    n = len(model.estimators_)
    return np.sqrt(np.maximum(square / n - (total / n) ** 2, 0))


class Fold:
    def __init__(self, path):
        b = joblib.load(path)
        self.window, self.fallback = b["window_model"], b["fallback_model"]
        self.window_threshold, self.fallback_threshold = b["window_threshold"], b["fallback_threshold"]
        self.prior, self.selected = b["prior"], (b["bound"], b["rate"])
        self.arms = {"fixed": (0.0, 0.0), "adaptive_on": FORCED}
        if self.selected != (0.0, 0.0):
            self.arms["selected"] = self.selected

    def run(self, stream, arms=None):
        idx = np.arange(len(stream.new))
        arms = arms or list(self.arms)
        reach = max(self.arms[a][0] for a in arms) + 1e-9
        needed = [s for s in SCALES if abs(s - 1) <= reach]   # scales outside the bound are never used
        part, _ = Corpus.tables(stream, idx, self.window, self.fallback, scales=needed)
        probs = np.full((len(SCALES), len(idx)), np.nan)
        for k, s in enumerate(needed):
            probs[SCALES.index(s)] = part[k]
        thr = np.where(stream.ready, self.window_threshold, self.fallback_threshold)
        out = {}
        for arm in arms:
            records = replay(stream, idx, probs, thr, self.prior, *self.arms[arm])
            self.attach_uncertainty(stream, records)
            out[arm] = records
        return out

    def attach_uncertainty(self, stream, records):
        scales = np.array([r["scale"] for r in records])
        spread = np.zeros(len(records))
        for s in np.unique(scales):
            for model, data, mask in ((self.window, stream.w, stream.ready), (self.fallback, stream.x, ~stream.ready)):
                m = (scales == s) & mask
                if m.any():
                    spread[m] = tree_spread(model, data[m] * s)
        for r, sp, ready in zip(records, spread, stream.ready):
            r["uncertainty"] = uncertainty(r["probability"], r["threshold"], sp, ready)
            r["uncertain"] = int(r["uncertainty"] >= UNCERTAIN)


def summarize(truth, records, reset):
    truth = np.asarray(truth, int)
    warn = [r["warning"] for r in records]
    base = rates(truth, warn, reset) if 0 < truth.sum() < len(truth) else {}
    m = metrics([(int(t), r["warning"], float(r["probability"])) for t, r in zip(truth, records)])
    scales = [r["scale"] for r in records]
    return dict(frames=len(records), recall=m["recall"], fpr=m["fpr"], precision=m["precision"],
                macro_f1=m["macro_f1"], auroc=m["auroc"], brier=m["brier"],
                false_episodes=base.get("false_runs"), false_per_awake_hour=base.get("false_per_awake_hour"),
                uncertain_share=mean(r["uncertain"] for r in records),
                updates=sum(r["reason"].startswith("reference updated") for r in records),
                rollbacks=sum(r["adaptation_status"] == "rolled_back" for r in records),
                min_scale=min(scales), max_scale=max(scales))


def drowsy_runs(rows):
    """(start, end) positions of label-1 runs without gaps, length >= MIN_RUN."""
    runs, start = [], None
    for i, r in enumerate(rows):
        continues = (start is not None and r["label"] == "1" and r["sequence_id"] == rows[i - 1]["sequence_id"]
                     and int(r["gap_before"]) == 0)
        if r["label"] == "1" and not continues:
            if start is not None and i - start >= MIN_RUN:
                runs.append((start, i))
            start = i
        elif r["label"] != "1" and start is not None:
            if i - start >= MIN_RUN:
                runs.append((start, i))
            start = None
    if start is not None and len(rows) - start >= MIN_RUN:
        runs.append((start, len(rows)))
    return runs


def thirds(values):
    third = len(values) // 3
    return values[:third], values[third:len(values) - third], values[len(values) - third:]


def run(final, out):
    index = list(read_csv(PREPARED / "frame_index.csv"))
    ear_by_row = {int(r["row_id"]): float(r["ear"]) for r in read_csv(PREPARED / "features.csv")}
    folds = {r["driver_id"]: r["fold"] for r in read_csv(PREPARED / "driver_folds.csv") if r["role"] == "test"}
    reference = {name: {int(r["row_id"]): r for r in read_csv(final / f"{name}_predictions.csv")}
                 for name in ("fixed", "forced_on")}
    rng = np.random.default_rng(SEED)
    robustness, cold, repeated, uncertain_rows, checks = [], [], [], [], []

    for driver, fold_id in sorted(folds.items(), key=lambda t: t[1]):
        fold = Fold(final / "models" / f"fold_{fold_id}.joblib")
        rows = [r for r in index if r["driver_id"] == driver]
        ear = np.array([ear_by_row[int(r["row_id"])] for r in rows])
        truth = np.array([int(r["label"]) for r in rows])
        seq = np.array([int(r["sequence_id"]) for r in rows])
        new = np.r_[True, seq[1:] != seq[:-1]]
        gap = np.array([int(r["gap_before"]) > 0 for r in rows]) & ~new
        position = np.zeros(len(rows))
        for s in np.unique(seq):
            m = seq == s
            position[m] = np.linspace(0, 1, m.sum())

        # Clean replay must reproduce the final predictions exactly.
        clean = fold.run(build(ear, new, gap))
        for arm, name in (("fixed", "fixed"), ("adaptive_on", "forced_on")):
            ref = [reference[name][int(r["row_id"])] for r in rows]
            diff = max(abs(a["probability"] - float(b["probability"])) for a, b in zip(clean[arm], ref))
            bad = sum(a["warning"] != int(b["warning"])
                      or ("adaptation_status" in b and a["adaptation_status"] != b["adaptation_status"])
                      or abs(a["uncertainty"] - float(b["uncertainty"])) > 1e-9
                      for a, b in zip(clean[arm], ref))
            if diff > 1e-9 or bad:
                raise AssertionError(f"Scenario engine differs from Final for {driver} {arm}: {diff} {bad}")
            checks.append(dict(driver=driver, arm=arm, max_abs_difference=diff, mismatches=bad))
        reset_clean = new | gap
        for arm, records in clean.items():
            robustness.append(dict(driver=driver, scenario="D01_clean", level=0, arm=arm,
                                   **summarize(truth, records, reset_clean)))
            # D12: decision quality on frames flagged certain vs uncertain.
            unc = np.array([r["uncertain"] for r in records], bool)
            score_u = np.array([r["uncertainty"] for r in records])
            error = np.array([r["warning"] for r in records]) != truth
            error_auroc = float(roc_auc_score(error, score_u))   # does the score rank wrong decisions higher?
            for flag, mask in (("all", np.ones(len(unc), bool)), ("certain", ~unc), ("uncertain", unc)):
                uncertain_rows.append(dict(driver=driver, arm=arm, subset=flag, frames=int(mask.sum()),
                                           share=float(mask.mean()), error_rate=float(error[mask].mean()),
                                           recall=float((~error[mask & (truth == 1)]).mean()) if (mask & (truth == 1)).any() else None,
                                           fpr=float(error[mask & (truth == 0)].mean()) if (mask & (truth == 0)).any() else None,
                                           warning_share=float(np.mean([records[i]["warning"] for i in np.flatnonzero(mask)])),
                                           uncertainty_error_auroc=error_auroc))

        def perturbed(name, level, values, keep=None):
            k = np.ones(len(values), bool) if keep is None else keep
            # Removed frames become gaps before the next retained frame of the same recording.
            new_k = new[k] | np.r_[True, seq[k][1:] != seq[k][:-1]]
            idx_k = np.flatnonzero(k)
            gap_k = (np.r_[False, np.diff(idx_k) > 1] | gap[k]) & ~new_k
            result = fold.run(build(values[k], new_k, gap_k))
            for arm, records in result.items():
                robustness.append(dict(driver=driver, scenario=name, level=level, arm=arm,
                                       **summarize(truth[k], records, new_k | gap_k)))
                if keep is not None:   # clean reference on the identical retained frames
                    robustness.append(dict(driver=driver, scenario=name + "_clean_same_frames", level=level, arm=arm,
                                           **summarize(truth[k], [clean[arm][i] for i in idx_k], new_k | gap_k)))

        for delta in DRIFT:
            perturbed("D03_drift", delta, ear * (1 + delta * position))
        for sigma in NOISE:
            perturbed("D07_noise", sigma, np.clip(ear + rng.normal(0, sigma, len(ear)), 0.01, None))
        for share in DROP:
            perturbed("D08_drop", share, ear, rng.random(len(ear)) >= share)
        mixed = np.clip(ear * (1 + COMBINED["drift"] * position) + rng.normal(0, COMBINED["noise"], len(ear)), 0.01, None)
        perturbed("D10_combined", 1, mixed, rng.random(len(ear)) >= COMBINED["drop"])

        # D02: independent cold start at the first frame of every drowsy run.
        runs = drowsy_runs(rows)
        for a, b in runs:
            stop = min(len(rows), b + TAIL)
            stop = a + int(np.argmax(np.r_[new[a + 1:stop], True])) + 1 if new[a + 1:stop].any() else stop
            s_new = np.zeros(stop - a, bool)
            s_new[0] = True
            result = fold.run(build(ear[a:stop], s_new, gap[a:stop] & ~s_new))
            length = b - a
            for arm, records in result.items():
                warn = np.array([r["warning"] for r in records[:length]])
                hits = np.flatnonzero(warn)
                context = np.array([clean[arm][i]["warning"] for i in range(a, b)])
                upd = [r for r in records[:length] if r["reason"].startswith("reference updated")]
                cold.append(dict(driver=driver, arm=arm, sequence=int(seq[a]), start_frame=int(rows[a]["frame"]),
                                 length=length, delay_frames=int(hits[0]) if len(hits) else None,
                                 within_1s=int(len(hits) > 0 and hits[0] < 30), within_2s=int(len(hits) > 0 and hits[0] < 60),
                                 run_recall=float(warn.mean()), last_third_recall=float(thirds(warn)[2].mean()) if length >= 3 else None,
                                 in_context_recall=float(context.mean()),
                                 updates_during_drowsy=len(upd), scale_at_run_end=records[length - 1]["scale"],
                                 rollbacks=sum(r["adaptation_status"] == "rolled_back" for r in records[:length]),
                                 paused_share=mean(r["adaptation_status"] == "paused" for r in records[:length])))

        # D04: all qualifying drowsy runs replayed back to back; calibrator state persists.
        parts = [np.arange(a, b) for a, b in runs]
        order = np.concatenate(parts)
        c_new = np.zeros(len(order), bool)
        c_new[0] = True
        c_gap = np.zeros(len(order), bool)
        c_gap[np.cumsum([len(p) for p in parts])[:-1]] = True
        result = fold.run(build(ear[order], c_new, c_gap))
        for arm, records in result.items():
            warn = np.array([r["warning"] for r in records])
            first, middle, last = thirds(warn)
            sc = [r["scale"] for r in records]
            repeated.append(dict(driver=driver, arm=arm, runs=len(parts), frames=len(order),
                                 minutes=len(order) / 1800, recall=float(warn.mean()),
                                 first_third_recall=float(first.mean()), middle_third_recall=float(middle.mean()),
                                 last_third_recall=float(last.mean()),
                                 updates=sum(r["reason"].startswith("reference updated") for r in records),
                                 rollbacks=sum(r["adaptation_status"] == "rolled_back" for r in records),
                                 final_scale=sc[-1], min_scale=min(sc), max_scale=max(sc),
                                 paused_share=mean(r["adaptation_status"] == "paused" for r in records)))
        print(f"driver {driver}: {len(runs)} drowsy runs, scenarios complete", flush=True)

    write_rows(out / "stream_check.csv", checks)
    write_rows(out / "robustness.csv", robustness)
    write_rows(out / "D02_cold_start.csv", cold)
    write_rows(out / "D04_repeated_drowsiness.csv", repeated)
    write_rows(out / "D12_uncertainty.csv", uncertain_rows)

    # Equal-driver summaries.
    summary = []
    keys = sorted({(r["scenario"], r["level"], r["arm"]) for r in robustness}, key=str)
    for scenario, level, arm in keys:
        group = [r for r in robustness if (r["scenario"], r["level"], r["arm"]) == (scenario, level, arm)]
        row = dict(scenario=scenario, level=level, arm=arm, drivers=len(group))
        for k in ("recall", "fpr", "macro_f1", "auroc", "false_episodes", "uncertain_share", "updates", "rollbacks"):
            vals = [g[k] for g in group if g[k] is not None]
            row[k] = mean(vals) if vals else None
        summary.append(row)
    for arm in ("fixed", "adaptive_on"):
        group = [c for c in cold if c["arm"] == arm]
        by_driver = {}
        for c in group:
            by_driver.setdefault(c["driver"], []).append(c)
        summary.append(dict(scenario="D02_cold_start", level=MIN_RUN, arm=arm, drivers=len(by_driver),
                            recall=mean(mean(c["run_recall"] for c in v) for v in by_driver.values()),
                            fpr=None, macro_f1=None, auroc=None, false_episodes=None, uncertain_share=None,
                            updates=sum(c["updates_during_drowsy"] for c in group),
                            rollbacks=sum(c["rollbacks"] for c in group),
                            runs=len(group), detected=sum(c["delay_frames"] is not None for c in group),
                            within_1s=sum(c["within_1s"] for c in group), within_2s=sum(c["within_2s"] for c in group),
                            in_context_recall=mean(mean(c["in_context_recall"] for c in v) for v in by_driver.values())))
        rep = [r for r in repeated if r["arm"] == arm]
        summary.append(dict(scenario="D04_repeated", level=MIN_RUN, arm=arm, drivers=len(rep),
                            recall=mean(r["recall"] for r in rep), fpr=None, macro_f1=None, auroc=None,
                            false_episodes=None, uncertain_share=None,
                            updates=sum(r["updates"] for r in rep), rollbacks=sum(r["rollbacks"] for r in rep),
                            first_third_recall=mean(r["first_third_recall"] for r in rep),
                            last_third_recall=mean(r["last_third_recall"] for r in rep)))
    write_rows(out / "scenarios_summary.csv", [{k: r.get(k) for k in dict.fromkeys(k for s in summary for k in s)}
                                               for r in summary])
    config = dict(seed=SEED, noise_sd=NOISE, drop_share=DROP, drift=DRIFT, combined=COMBINED, min_run=MIN_RUN,
                  cold_start_tail_frames=TAIL, arms=dict(fixed=(0.0, 0.0), adaptive_on=FORCED),
                  note="Selected setting is OFF in every fold, so it equals the fixed arm.")
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final", type=Path, default=RESULTS / "Final")
    parser.add_argument("--output", type=Path, default=RESULTS / "Scenarios")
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
