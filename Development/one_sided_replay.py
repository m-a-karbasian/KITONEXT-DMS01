"""Driver-disjoint comparison of a global threshold reduction and a gated EAR reference."""
import argparse
from pathlib import Path

import numpy as np

from baseline_inputs import DATA, driver_splits, load_inputs
from check_environment import make_baselines
from ear_window_experiment import make_windows
from score_replay import read_csv
from train_baselines import RESULTS, write_rows


def personalize(mean_ear, prob, threshold, ready, reset, prior):
    """Decide from the previous reference before considering the current update."""
    shift = np.zeros(len(prob))
    updates = 0
    ref = prior
    stable = 0
    for i in range(len(prob)):
        if reset[i]:
            ref, stable = prior, 0
        if not ready[i]:
            continue
        # Relative deficit of the trailing 15-frame mean; saturates at 20%.
        shift[i] = np.clip((ref - mean_ear[i]) / (0.2 * ref), 0, 1)
        # Below this gate every candidate is clear of its warning boundary.
        if prob[i] < min(0.4, threshold - 0.10):
            stable += 1
            if stable >= 5:
                ref = np.clip(0.98 * ref + 0.02 * mean_ear[i], prior * 0.85, prior * 1.15)
                updates += 1
        else:
            stable = 0
    return shift, updates


def starts(mask, reset):
    return np.flatnonzero(mask & (reset | ~np.r_[False, mask[:-1]]))


def evaluate(stream, reduction, personal=False):
    y, prob, threshold, ready, reset, shift = stream
    warn = prob >= threshold - reduction * (shift if personal else ready)
    false = warn & ~y
    false_runs = len(starts(false, reset))
    return dict(recall=warn[y].mean(), fpr=false.sum() / (~y).sum(),
                false_runs=false_runs, false_per_awake_hour=false_runs * 108000 / (~y).sum()), warn


def run(out):
    features, labels, ids, _ = load_inputs()
    x, y, drivers = map(np.asarray, (features, labels, ids))
    w = make_windows(x[:, 0])
    valid = np.isfinite(w[:, 0])
    meta = list(read_csv(DATA / "frame_index.csv"))
    seq = np.array([int(r["sequence_id"]) for r in meta])
    frame = np.array([int(r["frame"]) for r in meta])
    reset = np.r_[True, (np.diff(seq) != 0) | (np.diff(frame) != 1)]
    prior_results = {r["driver"]: r for r in read_csv(RESULTS / "EAR_Window_30/comparison.csv")
                     if r["variant"] == "raw30"}
    fallback = {r["driver"]: float(r["forest_threshold"])
                for r in read_csv(RESULTS / "Stage_3/baseline_comparison.csv")}
    scores, episodes = [], []
    for _, dev, test, inner in driver_splits(ids):
        threshold = float(prior_results[test]["threshold"])

        def replay(training, held):
            tr, te = np.isin(drivers, training), drivers == held
            ready = valid[te]
            prob = np.empty(te.sum())
            for inputs, train_mask, active in ((w, tr & valid, ready), (x, tr, ~ready)):
                model = make_baselines()["forest"].fit(inputs[train_mask], y[train_mask])
                prob[active] = model.predict_proba(inputs[np.flatnonzero(te)[active]])[:, 1]
            prior = np.median(x[tr & (y == 0), 3])
            shift, updates = personalize(x[te, 3], prob, threshold, ready, reset[te], prior)
            return (y[te].astype(bool), prob, np.where(ready, threshold, fallback[test]),
                    ready, reset[te], shift), updates

        development = [replay(train, val)[0] for train, val in inner]

        def average(delta, personal, key):
            return np.mean([evaluate(s, delta, personal)[0][key] for s in development])

        # Maximize development recall within +2 percentage points of baseline FPR.
        budget = average(0, False, "fpr") + 0.02
        caps = [d for d in (0, .025, .05, .075, .10) if average(d, True, "fpr") <= budget]
        cap = max(caps, key=lambda d: (average(d, True, "recall"), -d))
        target = average(cap, True, "false_per_awake_hour")
        # Match the personal policy's event rate within the same frame-FPR budget.
        grid = [d for d in np.linspace(0, .10, 41) if average(d, False, "fpr") <= budget]
        delta = min(grid, key=lambda d: (abs(average(d, False, "false_per_awake_hour") - target), d))
        stream, updates = replay(dev, test)
        truth, _, _, _, boundaries, _ = stream
        local = np.flatnonzero(drivers == test)
        begin = starts(truth, boundaries)
        stop = np.flatnonzero(truth & np.r_[~truth[1:] | boundaries[1:], True]) + 1
        base_metrics, base = evaluate(stream, 0)
        for key in ("recall", "fpr"):
            assert np.isclose(base_metrics[key], float(prior_results[test][key]))
        for name, adj, personal in (("fixed", 0, False), ("global", delta, False), ("personal", cap, True)):
            metrics, warn = evaluate(stream, adj, personal)
            assert np.all(warn[base])
            delays, gains, recovered = [], [], 0
            for a, b in zip(begin, stop, strict=True):
                hits, base_hits = np.flatnonzero(warn[a:b]), np.flatnonzero(base[a:b])
                delay = int(hits[0]) if len(hits) else None
                if delay is not None:
                    delays.append(delay)
                    if len(base_hits):
                        gains.append(int(base_hits[0]) - delay)
                    else:
                        recovered += 1
                episodes.append(dict(driver=test, method=name, sequence=seq[local[a]],
                                     first_frame=frame[local[a]], length=b-a, delay_frames=delay))
            scores.append(dict(driver=test, method=name, frames=len(truth), threshold=threshold,
                               reduction=adj, updates=updates if personal else 0,
                               dev_false_per_hour=average(adj, personal, "false_per_awake_hour"),
                               **metrics, episodes=len(begin), missed=len(begin)-len(delays),
                               recovered=recovered, paired_episodes=len(gains), total_frames_earlier=sum(gains)))
        print(test, cap, delta, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "comparison.csv", scores)
    write_rows(out / "episodes.csv", episodes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "One_Sided_Replay")
    run(parser.parse_args().output)
