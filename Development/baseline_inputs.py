"""Load causal baseline inputs and verify the complete nested driver split."""

import csv
import math
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "Datasets" / "prepared"
COLUMNS = ("ear", "ear_delta", "ear_mean_5", "ear_mean_15")


def load_inputs():
    features, labels, drivers = [], [], []
    sequence_state = {}
    resets = 0
    with (DATA / "features.csv").open(newline="") as x, (DATA / "frame_index.csv").open(newline="") as y:
        for row_id, (feature, frame) in enumerate(zip_longest(csv.DictReader(x), csv.DictReader(y)), 1):
            if not feature or not frame or feature["row_id"] != frame["row_id"] or int(frame["row_id"]) != row_id:
                raise ValueError(f"Misaligned data at row {row_id}")
            driver, sequence = frame["driver_id"], frame["sequence_id"]
            number, gap = int(frame["frame"]), int(frame["gap_before"])
            previous = sequence_state.get(sequence)
            if previous and (previous[0] != driver or number - previous[1] - 1 != gap):
                raise ValueError(f"Invalid sequence at row {row_id}")
            if gap < 0 or (previous is None and gap != 0):
                raise ValueError(f"Invalid gap at row {row_id}")
            reset = previous is None or gap > 0
            if reset != (feature["ear_delta"] == ""):
                raise ValueError(f"Unexpected delta at row {row_id}")
            values = [0.0 if col == "ear_delta" and reset else float(feature[col]) for col in COLUMNS]
            if not all(math.isfinite(v) for v in values) or frame["label"] not in ("0", "1"):
                raise ValueError(f"Invalid value at row {row_id}")
            features.append(values)
            labels.append(int(frame["label"]))
            drivers.append(driver)
            resets += int(reset)
            sequence_state[sequence] = (driver, number)
    if (len(features), len(set(drivers)), len(sequence_state)) != (65929, 4, 27):
        raise ValueError("Unexpected dataset dimensions")
    return features, labels, drivers, resets


def driver_splits(drivers):
    roles = defaultdict(dict)
    with (DATA / "driver_folds.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            fold = roles[row["fold"]]
            driver, role = row["driver_id"], row["role"]
            if driver in fold or role not in ("test", "development"):
                raise ValueError("Duplicate or invalid driver assignment")
            fold[driver] = role
    seen = set()
    splits = []
    for fold, assignment in sorted(roles.items()):
        test = [d for d in assignment if assignment[d] == "test"]
        development = tuple(sorted(d for d in assignment if assignment[d] == "development"))
        if set(assignment) != set(drivers) or len(test) != 1 or len(development) != 3 or test[0] in seen:
            raise ValueError(f"Invalid outer fold {fold}")
        seen.add(test[0])
        inner = [(tuple(d for d in development if d != val), val) for val in development]
        splits.append((fold, development, test[0], inner))
    if seen != set(drivers):
        raise ValueError("Incomplete test coverage")
    return splits


def verify():
    features, labels, drivers, resets = load_inputs()
    counts = Counter(zip(drivers, labels))
    splits = driver_splits(drivers)
    for fold, dev, test, inner in splits:
        for train, val in inner:
            if any(not counts[d, c] for d in (*train, val, test) for c in (0, 1)):
                raise ValueError(f"Missing class in fold {fold}")
        print(f"Fold {fold}: test {test}, n={drivers.count(test)}, development {','.join(dev)}, inner splits={len(inner)}")
    print(f"Verified {len(features)} rows, {len(COLUMNS)} inputs, {resets} neutral delta resets.")


if __name__ == "__main__":
    verify()
