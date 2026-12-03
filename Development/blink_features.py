"""Paired feature ablations on causal raw EAR windows with frozen operating points."""
import numpy as np

from alarm_timing import alarms, score_warnings
from baseline_inputs import DATA, driver_splits, load_inputs
from check_environment import make_baselines
from ear_window_experiment import make_windows
from score_replay import read_csv
from train_baselines import RESULTS, write_rows


def blink_features(w):
    """Use only completed 30-frame windows. Speed units are EAR per frame."""
    ref = np.percentile(w, 80, axis=1)
    low = w < .80 * ref[:, None]
    streak = np.zeros(len(w), int)
    longest = streak.copy()
    speed = np.zeros(len(w))
    # A complete proxy blink requires open -> low -> reopened within this window.
    armed = np.zeros(len(w), bool)
    active = armed.copy()
    bottom = np.zeros(len(w))
    bottom_time = streak.copy()
    for i, ear in enumerate(w.T):
        streak = np.where(low[:, i], streak + 1, 0)
        longest = np.maximum(longest, streak)
        start = armed & ~active & low[:, i]
        deeper = start | (active & (ear <= bottom))
        bottom[deeper] = ear[deeper]
        bottom_time[deeper] = i
        active |= start
        opened = ear >= .90 * ref
        finish = active & opened & (bottom_time < i)
        speed[finish] = (ear[finish] - bottom[finish]) / (i - bottom_time[finish])
        active[finish] = False
        armed |= opened
    return longest, speed


def run():
    features, labels, drivers, _ = load_inputs()
    x, y, ids = map(np.asarray, (features, labels, drivers))
    w = make_windows(x[:, 0])
    ready = np.isfinite(w[:, 0])
    longest, speed = blink_features(w[ready])
    variants = {"raw30": w[ready], "low_duration": np.column_stack((w[ready], longest)),
                "reopening": np.column_stack((w[ready], speed))}
    compact = ids[ready]
    meta = list(read_csv(DATA / "frame_index.csv"))
    seq = np.array([int(r["sequence_id"]) for r in meta])
    frame = np.array([int(r["frame"]) for r in meta])
    reset = np.r_[True, (np.diff(seq) != 0) | (np.diff(frame) != 1)]
    settings = {r["driver"]: float(r["threshold"]) for r in
                read_csv(RESULTS / "EAR_Window_30/comparison.csv") if r["variant"] == "raw30"}
    warm = {r["driver"]: float(r["forest_threshold"]) for r in read_csv(RESULTS / "Stage_3/baseline_comparison.csv")}
    rows, episodes = [], []
    for _, dev, test, _ in driver_splits(drivers):
        train, held = np.isin(ids, dev), ids == test
        usable = ready[held]
        backup = make_baselines()["forest"].fit(x[train], y[train])
        margin = np.empty(held.sum())
        margin[~usable] = backup.predict_proba(x[held & ~ready])[:, 1] - warm[test]
        train_windows = np.isin(compact, dev)
        for name, inputs in variants.items():
            model = make_baselines()["forest"].fit(inputs[train_windows], y[ready][train_windows])
            margin[usable] = model.predict_proba(inputs[compact == test])[:, 1] - settings[test]
            stream = y[held].astype(bool), margin, reset[held], seq[held], frame[held]
            warn = alarms(margin, reset[held], 2, 0)
            totals, events = score_warnings(stream, warn)
            totals["seq21_fp_frames"] = int(np.sum(warn & ~stream[0] & (seq[held] == 21)))
            rows.append(dict(driver=test, variant=name, **totals))
            episodes.extend(dict(driver=test, variant=name, **e) for e in events)
    out = RESULTS / "Blink_Features"
    out.mkdir(exist_ok=True, parents=True)
    write_rows(out / "comparison.csv", rows)
    write_rows(out / "episodes.csv", episodes)


if __name__ == "__main__":
    run()
