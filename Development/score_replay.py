"""Score two complete out-of-fold replays. Prediction CSV: row_id,fold,probability,warning."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import mean

PREPARED = Path(__file__).resolve().parents[1] / "Datasets" / "prepared"


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        yield from csv.DictReader(file)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def difference(a, b):
    return None if a is None or b is None else a - b


def metrics(samples):
    counts = Counter((label, warning) for label, warning, _ in samples)
    tn, fp, fn, tp = (counts[key] for key in [(0, 0), (0, 1), (1, 0), (1, 1)])
    positives, negatives = tp + fn, tn + fp
    negatives_below = favorable = 0
    for _, tied in groupby(sorted(samples, key=lambda x: x[2]), key=lambda x: x[2]):
        labels = [x[0] for x in tied]
        pos = sum(labels)
        neg = len(labels) - pos
        favorable += pos * (negatives_below + neg / 2)
        negatives_below += neg
    return dict(n=len(samples), tp=tp, fp=fp, tn=tn, fn=fn,
                recall=ratio(tp, positives), fpr=ratio(fp, negatives),
                missed_rate=ratio(fn, positives), precision=ratio(tp, tp + fp),
                macro_f1=(tp / (2*tp + fp + fn) + tn / (2*tn + fp + fn)
                          if positives and negatives else None),
                auroc=ratio(favorable, positives * negatives),
                brier=mean((p-y)**2 for y, _, p in samples))


def read_predictions(path, expected):
    result = {}
    for row in read_csv(path):
        key = int(row["row_id"])
        if key in result or key not in expected or row["fold"] != expected[key]:
            raise ValueError(f"{path}: duplicate, unknown or wrong-fold row {key}")
        p, w = float(row["probability"]), int(row["warning"])
        if not 0 <= p <= 1 or w not in (0, 1):
            raise ValueError(f"{path}: invalid prediction at row {key}")
        result[key] = (w, p)
    if result.keys() != expected.keys():
        raise ValueError(f"{path}: incomplete replay")
    return result


def compare(rows, fixed, adaptive):
    versions = {}
    runs = []
    for (_, label), grouped in groupby(rows, key=lambda r: (r["sequence_id"], r["label"])):
        if label == "1":
            for _, consecutive in groupby(enumerate(grouped), key=lambda t: int(t[1]["frame"]) - t[0]):
                ids = [int(row["row_id"]) for _, row in consecutive]
                if len(ids) >= 30:
                    runs.append(ids)
    for name, predictions in [("fixed", fixed), ("adaptive", adaptive)]:
        result = metrics([(int(r["label"]), *predictions[int(r["row_id"])]) for r in rows])
        first = [predictions[i][0] for run in runs for i in run[:len(run)//3]]
        last = [predictions[i][0] for run in runs for i in run[-(len(run)//3):]]
        result.update(long_runs=len(runs), tail_frames=len(last),
                      early_recall=ratio(sum(first), len(first)), late_recall=ratio(sum(last), len(last)))
        result["late_minus_early_pp"] = (100 * (result["late_recall"]-result["early_recall"])
                                          if last else None)
        versions[name] = result
    f, a = versions["fixed"], versions["adaptive"]
    changes = {name: difference(x, y) for name, x, y in [
        ("macro_f1_gain_pp", a["macro_f1"], f["macro_f1"]), ("recall_gain_pp", a["recall"], f["recall"]),
        ("fpr_reduction_pp", f["fpr"], a["fpr"]), ("unsafe_adaptation_pp", f["late_recall"], a["late_recall"])]}
    versions["changes"] = {k: 100*v if v is not None else None for k, v in changes.items()}
    return versions


def score(fixed_path, adaptive_path):
    folds = {r["driver_id"]: r["fold"] for r in read_csv(PREPARED / "driver_folds.csv") if r["role"] == "test"}
    rows = list(read_csv(PREPARED / "frame_index.csv"))
    expected = {int(r["row_id"]): folds[r["driver_id"]] for r in rows}
    fixed, adaptive = (read_predictions(p, expected) for p in (fixed_path, adaptive_path))
    groups = defaultdict(list)
    for row in rows:
        groups[row["driver_id"]].append(row)
    drivers = {d: compare(g, fixed, adaptive) for d, g in groups.items()}
    averages = {}
    for section in ("fixed", "adaptive", "changes"):
        averages[section] = {}
        for key in next(iter(drivers.values()))[section]:
            if key in {"n", "tp", "tn", "fp", "fn", "long_runs", "tail_frames"}:
                continue
            values = [d[section][key] for d in drivers.values() if d[section][key] is not None]
            averages[section][key] = dict(mean=mean(values) if values else None, valid_drivers=len(values))
    return dict(drivers=drivers, equal_driver_average=averages, pooled=compare(rows, fixed, adaptive))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("adaptive", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.fixed, args.adaptive), indent=2, allow_nan=False))
