"""Prepare ordered eye features and leave-one-driver-out splits without fitting models."""

import csv
import json
import math
import re
from collections import Counter, defaultdict, deque
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "Datasets" / "eye_features.csv"
OUT = RAW.parent / "prepared"
NAME = re.compile(r"(\d+)_(.+)_(\d+)_(notdrowsy|drowsy)\.jpg")
FEATURES = ["ear", "ear_delta", "ear_mean_5", "ear_mean_15"]


def read_sequences():
    sequences = defaultdict(dict)
    with RAW.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            match = NAME.fullmatch(row["image_name"])
            if match is None:
                raise ValueError(row["image_name"])
            driver, recording, number, state = match.groups()
            frame, ear, label = int(number), float(row["ear"]), int(row["label"])
            frames = sequences[driver, recording]
            if frame in frames or not math.isfinite(ear) or label != int(state == "drowsy"):
                raise ValueError(f"Invalid source record: {row}")
            frames[frame] = (ear, label)
    return sequences


def prepare():
    sequences = read_sequences()
    OUT.mkdir(exist_ok=True)
    drivers = sorted({driver for driver, _ in sequences})
    labels = Counter()
    gaps = missing = row_id = 0
    with (OUT / "features.csv").open("w", newline="") as features, (
        OUT / "frame_index.csv"
    ).open("w", newline="") as index:
        x, meta = csv.writer(features), csv.writer(index)
        x.writerow(["row_id", *FEATURES])
        meta.writerow(["row_id", "driver_id", "sequence_id", "frame", "gap_before", "label"])
        for seq_id, ((driver, _), frames) in enumerate(sorted(sequences.items()), 1):
            history = deque(maxlen=15)
            previous = None
            for frame, (ear, label) in sorted(frames.items()):
                gap = 0 if previous is None else frame - previous - 1
                if gap:
                    history.clear()
                    gaps += 1
                    missing += gap
                delta = ear - history[-1] if history else ""
                history.append(ear)
                short = list(history)[-5:]
                row_id += 1
                x.writerow([row_id, ear, delta, sum(short) / len(short), sum(history) / len(history)])
                meta.writerow([row_id, driver, seq_id, frame, gap, label])
                previous = frame
                labels[label] += 1
    with (OUT / "driver_folds.csv").open("w", newline="") as out:
        folds = csv.writer(out)
        folds.writerow(["fold", "driver_id", "role"])
        for fold, held_out in enumerate(drivers, 1):
            for driver in drivers:
                folds.writerow([fold, driver, "test" if driver == held_out else "development"])
    report = {
        "rows": row_id, "drivers": drivers, "sequences": len(sequences),
        "labels": labels, "internal_missing_frames": missing, "gap_events": gaps,
        "model_input_columns": FEATURES, "join_key": "row_id",
        "windows": "Current and preceding consecutive frames. Short windows at start and after gaps.",
        "ear_delta": "Blank when the immediately preceding frame is unavailable.",
        "folds": "Use development drivers for fitting and tuning. Hold out the test driver.",
    }
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    prepare()
