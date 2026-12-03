"""Compare frozen Stage 3 forest predictions with causal 30-frame forests."""
import argparse
import tempfile
from collections import deque
from pathlib import Path

import numpy as np
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from baseline_inputs import DATA, driver_splits, load_inputs
from check_environment import make_baselines
from score_replay import metrics, read_csv
from train_baselines import RESULTS, tune, write_rows


def make_windows(ear):
    windows = np.full((len(ear), 30), np.nan)
    history = deque(maxlen=30)
    previous = None
    for i, frame in enumerate(read_csv(DATA / "frame_index.csv")):
        position = (frame["sequence_id"], int(frame["frame"]))
        if previous != (position[0], position[1] - 1):
            history.clear()
        history.append(ear[i])
        if len(history) == 30:
            windows[i] = history
        previous = position
    return windows


def run(out):
    features, labels, identities, _ = load_inputs()
    x, y, drivers = map(np.asarray, (features, labels, identities))
    windows = make_windows(x[:, 0])
    ready = np.isfinite(windows[:, 0])
    compact_drivers, compact_labels = drivers[ready], y[ready]
    forest = make_baselines()["forest"]
    rows = list(read_csv(RESULTS / "Stage_3/forest_predictions.csv"))
    if [int(r["row_id"]) for r in rows] != list(range(1, len(y) + 1)):
        raise ValueError("Stage 3 forest replay does not align with input frames")
    base_prob = np.array([float(r["probability"]) for r in rows])
    base_warn = np.array([int(r["warning"]) for r in rows])
    base_settings = {r["fold"]: r for r in read_csv(RESULTS / "Stage_3/baseline_comparison.csv")}
    # The current EAR already occupies the last column of each complete window.
    variants = {"raw30": windows[ready], "combined": np.column_stack((windows[ready], x[ready, 1:]))}
    scores = []
    for fold, dev, test, inner in driver_splits(identities):
        test_mask = drivers == test
        eligible = ready[test_mask]
        train = np.isin(compact_drivers, dev)
        valid = compact_drivers == test
        for name in ("baseline", *variants):
            prob, warn = base_prob[test_mask].copy(), base_warn[test_mask].copy()
            threshold = float(base_settings[fold]["forest_threshold"])
            if name != "baseline":
                inputs = variants[name]
                _, _, threshold = tune(forest, inputs, compact_labels, compact_drivers, inner)
                model = clone(forest).fit(inputs[train], compact_labels[train])
                prob[eligible] = model.predict_proba(inputs[valid])[:, 1]
                warn[eligible] = prob[eligible] >= threshold
            report = metrics(list(zip(y[test_mask].tolist(), warn.tolist(), prob.tolist())))
            scores.append(dict(driver=test, variant=name, threshold=threshold,
                               full_windows=int(eligible.sum()), **report))
            print(test, name, round(report["macro_f1"], 4), flush=True)
    write_rows(out / "comparison.csv", scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "EAR_Window_30")
    dest = parser.parse_args().output.resolve()
    if dest.exists():
        parser.error("Choose a fresh output directory")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp, threadpool_limits(limits=1):
        stage = Path(tmp) / "results"
        stage.mkdir()
        run(stage)
        stage.rename(dest)
