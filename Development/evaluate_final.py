"""Final DMS-01 evaluation with the booklet metrics.

Arms (all from Testing & Results/Final, identical frames and initial models):
  fixed      - population model, adaptation OFF
  selected   - setting chosen by nested development selection (OFF in every fold)
  forced_on  - pre-specified conservative adaptation (bound 0.05, rate 0.005)

Per driver, equal-driver mean, worst driver and pooled frames: precision, recall,
FPR, missed rate, macro F1, AUROC, Brier, false-warning episodes, delay to first
warning, missed episodes, adaptation gain and unsafe adaptation (late-third recall
of drowsy runs >= 30 frames). CPU timing uses the streaming DriverMonitor.

Run: .\\.python311\\tools\\python.exe Development/evaluate_final.py [--final DIR] [--frames N]
"""
import argparse
import json
import tempfile
from pathlib import Path
from statistics import mean, median

import numpy as np
from threadpoolctl import threadpool_limits

from alarm_timing import score_warnings
from dms_system import FORCED, DriverMonitor
from score_replay import PREPARED, metrics, read_csv, score
from train_baselines import RESULTS, write_rows

ARMS = {"fixed": "fixed_predictions.csv", "selected": "adaptive_predictions.csv",
        "forced_on": "forced_on_predictions.csv"}
FPS = 30
SKIP = {"n", "tp", "fp", "tn", "fn", "long_runs", "tail_frames", "driver", "arm"}


def load_predictions(path):
    return {int(r["row_id"]): (int(r["warning"]), float(r["probability"])) for r in read_csv(path)}


def episode_metrics(rows, predictions):
    truth = np.array([r["label"] == "1" for r in rows])
    seq = np.array([int(r["sequence_id"]) for r in rows])
    frame = np.array([int(r["frame"]) for r in rows])
    reset = np.r_[True, (np.diff(seq) != 0) | (np.diff(frame) != 1)]
    warn = np.array([predictions[int(r["row_id"])][0] == 1 for r in rows])
    totals, episodes = score_warnings((truth, np.zeros(len(rows)), reset, seq, frame), warn)
    delays = [e["delay"] for e in episodes if e["delay"] is not None]
    fresh = [e["delay"] for e in episodes if e["delay"] is not None and not e["already_on"]]
    return dict(false_episodes=totals["false_runs"], false_per_awake_hour=totals["false_per_hour"],
                drowsy_episodes=totals["episodes"], missed_episodes=totals["missed"],
                eligible_30=totals["eligible_30"], timely_30=totals["timely_30"],
                eligible_60=totals["eligible_60"], timely_60=totals["timely_60"],
                median_delay_s=median(delays) / FPS if delays else None,
                median_fresh_delay_s=median(fresh) / FPS if fresh else None,
                already_on=sum(e["already_on"] for e in episodes)), episodes


def timing(final, frames):
    index = list(read_csv(PREPARED / "frame_index.csv"))
    ear = {int(r["row_id"]): float(r["ear"]) for r in read_csv(PREPARED / "features.csv")}
    folds = {r["driver_id"]: r["fold"] for r in read_csv(PREPARED / "driver_folds.csv") if r["role"] == "test"}
    rows = []
    for driver, fold in sorted(folds.items(), key=lambda t: t[1]):
        bundle = final / "models" / f"fold_{fold}.joblib"
        stream = [r for r in index if r["driver_id"] == driver][:frames]
        for arm, kwargs in (("fixed", dict(adaptive=False)), ("forced_on", dict(setting=FORCED))):
            monitor = DriverMonitor.from_bundle(bundle, **kwargs)
            step, adapt, previous = [], [], None
            for r in stream:
                gap = int(r["gap_before"]) > 0
                new = r["sequence_id"] != previous
                o = monitor.step(ear[int(r["row_id"])], new_recording=new, gap=gap and not new)
                previous = r["sequence_id"]
                step.append(o.latency_ms)
                adapt.append(o.adaptation_ms)
            rows.append(dict(fold=fold, driver=driver, arm=arm, frames=len(stream),
                             mean_step_ms=mean(step), median_step_ms=median(step),
                             p95_step_ms=float(np.percentile(step, 95)), max_step_ms=max(step),
                             mean_adaptation_ms=mean(adapt), p95_adaptation_ms=float(np.percentile(adapt, 95)),
                             realtime_budget_ms=1000 / FPS, bundle_mb=bundle.stat().st_size / 2**20,
                             window_nodes=sum(t.tree_.node_count for t in monitor.window_model.estimators_),
                             fallback_nodes=sum(t.tree_.node_count for t in monitor.fallback_model.estimators_)))
        print(f"timing fold {fold} done", flush=True)
    return rows


def run(final, out, frames):
    index = list(read_csv(PREPARED / "frame_index.csv"))
    drivers = sorted({r["driver_id"] for r in index})
    predictions = {arm: load_predictions(final / name) for arm, name in ARMS.items()}
    comparisons = {arm: score(final / ARMS["fixed"], final / ARMS[arm]) for arm in ("selected", "forced_on")}
    per_driver, episodes, summary = [], [], {}
    for arm in ARMS:
        source = comparisons["forced_on"]["drivers"] if arm != "selected" else comparisons["selected"]["drivers"]
        side = "fixed" if arm == "fixed" else "adaptive"
        for driver in drivers:
            rows = [r for r in index if r["driver_id"] == driver]
            extra, events = episode_metrics(rows, predictions[arm])
            per_driver.append(dict(driver=driver, arm=arm, **source[driver][side], **extra))
            episodes.extend(dict(driver=driver, arm=arm, **e) for e in events)
        arm_rows = [r for r in per_driver if r["arm"] == arm]
        averages = {}
        for key, value in arm_rows[0].items():
            if key in SKIP or not isinstance(value, (int, float)):
                continue
            values = [r[key] for r in arm_rows if r[key] is not None]
            averages[key] = mean(values) if values else None
        for key in ("false_episodes", "drowsy_episodes", "missed_episodes", "eligible_30", "timely_30",
                    "eligible_60", "timely_60", "already_on"):
            averages[key + "_total"] = sum(r[key] for r in arm_rows)
        worst = min(arm_rows, key=lambda r: r["macro_f1"])
        pooled = metrics([(int(r["label"]), *predictions[arm][int(r["row_id"])]) for r in index])
        summary[arm] = dict(equal_driver_mean=averages, pooled=pooled,
                            worst_driver=dict(driver=worst["driver"], macro_f1=worst["macro_f1"],
                                              recall=worst["recall"], fpr=worst["fpr"]))
    summary["adaptation"] = {arm: comparisons[arm]["equal_driver_average"]["changes"]
                             for arm in ("selected", "forced_on")}
    timings = timing(final, frames) if frames else []
    if timings:
        summary["cpu_timing"] = {arm: dict(median_step_ms=median(r["median_step_ms"] for r in timings if r["arm"] == arm),
                                           p95_step_ms=max(r["p95_step_ms"] for r in timings if r["arm"] == arm),
                                           mean_adaptation_ms=mean(r["mean_adaptation_ms"] for r in timings if r["arm"] == arm))
                                 for arm in ("fixed", "forced_on")}
        write_rows(out / "timing.csv", timings)
    write_rows(out / "per_driver.csv", per_driver)
    write_rows(out / "episodes.csv", episodes)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

    print(f"{'arm':10} {'recall':>7} {'FPR':>7} {'prec':>7} {'mF1':>7} {'AUROC':>7} {'Brier':>7} "
          f"{'late':>7} {'falseEp':>8} {'2s':>7} {'worst':>12}")
    for arm in ARMS:
        a, w = summary[arm]["equal_driver_mean"], summary[arm]["worst_driver"]
        print(f"{arm:10} {a['recall']:7.4f} {a['fpr']:7.4f} {a['precision']:7.4f} {a['macro_f1']:7.4f} "
              f"{a['auroc']:7.4f} {a['brier']:7.4f} {a['late_recall']:7.4f} {a['false_episodes_total']:8d} "
              f"{a['timely_60_total']:3d}/{a['eligible_60_total']:<3d} {w['driver']}:{w['macro_f1']:.3f}")
    print("adaptation changes (pp):", json.dumps(summary["adaptation"]))
    if timings:
        print("cpu timing:", json.dumps(summary["cpu_timing"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final", type=Path, default=RESULTS / "Final")
    parser.add_argument("--output", type=Path, default=None, help="Default: <final>/Evaluation")
    parser.add_argument("--frames", type=int, default=2000, help="Frames per fold for CPU timing (0 skips)")
    args = parser.parse_args()
    final = args.final.resolve()
    dest = (args.output or final / "Evaluation").resolve()
    if dest.exists():
        parser.error("Choose an unused --output directory")
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp, threadpool_limits(limits=1):
        stage = Path(temp) / "results"
        stage.mkdir()
        run(final, stage, args.frames)
        stage.rename(dest)
