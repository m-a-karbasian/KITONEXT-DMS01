"""Train and score the fixed DMS-01 candidates using nested driver holdouts."""

import csv
import tempfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.metrics import f1_score, recall_score
from threadpoolctl import threadpool_limits

from baseline_inputs import COLUMNS, DATA, driver_splits, load_inputs
from check_environment import make_baselines
from score_replay import metrics


THRESHOLDS = tuple(i / 100 for i in range(20, 81, 5))
RESULTS = DATA.parents[1] / "Testing & Results"


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tune(candidate, x, y, drivers, inner):
    validation = []
    for train, val in inner:
        train_mask = np.isin(drivers, train)
        val_mask = drivers == val
        model = clone(candidate).fit(x[train_mask], y[train_mask])
        validation.append((y[val_mask], model.predict_proba(x[val_mask])[:, 1]))
    scores = []
    for threshold in THRESHOLDS:
        f1, recall = [], []
        for truth, prob in validation:
            alarm = prob >= threshold
            f1.append(f1_score(truth, alarm, average="macro"))
            recall.append(recall_score(truth, alarm))
        scores.append((np.mean(f1), np.mean(recall), -abs(threshold - 0.5), threshold))
    f1, recall, _, threshold = max(scores)
    return f1, recall, threshold


def train(out):
    features, labels, identities, _ = load_inputs()
    x, y, drivers = map(np.asarray, (features, labels, identities))
    candidates = make_baselines()
    replays = {name: [] for name in (*candidates, "selected")}
    summary = []
    for fold, dev, test, inner in driver_splits(identities):
        tuning = {name: tune(model, x, y, drivers, inner) for name, model in candidates.items()}
        winner = max(candidates, key=lambda name: (*tuning[name][:2], name == "logistic"))
        dev_mask = np.isin(drivers, dev)
        test_ids = np.flatnonzero(drivers == test)
        row = dict(fold=fold, driver=test, frames=len(test_ids), selected=winner)
        for name, model in candidates.items():
            f1, recall, threshold = tuning[name]
            trained = clone(model).fit(x[dev_mask], y[dev_mask])
            prob = trained.predict_proba(x[test_ids])[:, 1]
            warning = (prob >= threshold).astype(int)
            entries = [dict(row_id=int(i)+1, fold=fold, probability=float(p), warning=int(w))
                       for i, p, w in zip(test_ids, prob, warning)]
            replays[name].extend(entries)
            if name == winner:
                replays["selected"].extend(entries)
                joblib.dump(dict(model=trained, name=name, threshold=threshold, features=COLUMNS,
                                 development=dev, held_out=test), out / f"fixed_fold_{fold}.joblib", compress=3)
            report = metrics(list(zip(y[test_ids].tolist(), warning.tolist(), prob.tolist())))
            for key, value in dict(threshold=threshold, inner_macro_f1=f1, inner_recall=recall, **report).items():
                row[f"{name}_{key}"] = value
        summary.append(row)
        print(f"Fold {fold}: driver {test}, selected {winner}", flush=True)
    write_rows(out / "baseline_comparison.csv", summary)
    for name, entries in replays.items():
        entries.sort(key=lambda entry: entry["row_id"])
        if [e["row_id"] for e in entries] != list(range(1, len(y)+1)):
            raise ValueError("Incomplete replay")
        write_rows(out / f"{name}_predictions.csv", entries)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "Stage_3")
    output = parser.parse_args().output.resolve()
    if output.exists():
        parser.error("Output already exists. Choose a fresh --output directory.")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp, threadpool_limits(limits=1):
        stage = Path(temp) / "results"
        stage.mkdir()
        train(stage)
        stage.rename(output)
