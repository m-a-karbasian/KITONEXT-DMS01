"""Select an unlabeled online calibration on development drivers and replay held-out streams."""
import argparse
import csv
import json
import math
import tempfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from baseline_inputs import DATA, driver_splits, load_inputs
from score_replay import read_csv, score
from train_baselines import RESULTS, write_rows


# Candidate log-odds slopes per unit of EAR. Other constants are fixed before replay.
SLOPES = (2., 5., 10.)
RATE = 0.02
BOUND = 0.05
STREAK = 5


def anchor(x, y, training):
    return float(np.median(x[training & (y == 0), 3]))


def replay(ids, means, probabilities, sequence, gap, initial, threshold, slope):
    reference, streak, previous = initial, 0, None
    gate = min(0.40, threshold - 0.05)
    for i, p in zip(ids, probabilities):
        if sequence[i] != previous:
            reference, streak = initial, 0
        previous = sequence[i]
        before = reference
        # Apply a bounded offset to the base log-odds; preserve exact endpoints.
        odds_multiplier = math.exp(slope * (before - initial))
        adjusted = p * odds_multiplier / (1 - p + p * odds_multiplier)
        warning = int(adjusted >= threshold)
        if gap[i]:
            reason = "gap"
        elif warning or p >= threshold:
            reason = "risk"
        elif max(p, adjusted) > gate:
            reason = "uncertain"
        else:
            reason = "eligible"
        streak = streak + 1 if reason == "eligible" else 0
        if streak >= STREAK:
            step = RATE * (means[i] - reference)
            reference = max(initial - BOUND, min(initial + BOUND, reference + step))
            reason = "update"
        yield i, adjusted, warning, before, reference, reason


def run(output):
    inputs, labels, identities, _ = load_inputs()
    x, y, drivers = map(np.asarray, (inputs, labels, identities))
    index = list(read_csv(DATA / "frame_index.csv"))
    sequence = [int(r["sequence_id"]) for r in index]
    gap = [int(r["gap_before"]) for r in index]
    baseline = RESULTS / "Stage_3"
    fixed = list(read_csv(baseline / "selected_predictions.csv"))
    validation, settings, predictions = [], [], []
    for fold, dev, held, inner in driver_splits(identities):
        bundle = joblib.load(baseline / f"fixed_fold_{fold}.joblib")
        model, threshold = bundle["model"], bundle["threshold"]
        assert bundle["held_out"] == held and set(bundle["development"]) == set(dev)
        scores = {s: [] for s in (0., *SLOPES)}
        for train, val in inner:
            mask = np.isin(drivers, train)
            ids = np.flatnonzero(drivers == val)
            p = clone(model).fit(x[mask], y[mask]).predict_proba(x[ids])[:, 1]
            base = anchor(x, y, mask)
            truth = y[ids]
            for slope in scores:
                if slope == 0:
                    w = p >= threshold
                else:
                    events = replay(ids, x[:, 3], p, sequence, gap, base, threshold, slope)
                    w = np.fromiter((e[2] for e in events), dtype=bool)
                scores[slope].append((w[truth == 1].mean(), w[truth == 0].mean()))
        averages = {s: np.mean(v, axis=0) for s, v in scores.items()}
        eligible = [s for s in SLOPES if averages[s][0] >= averages[0][0]]
        # If no active setting meets the constraint, evaluate the least recall loss
        # as an experimental challenger and flag the failed development constraint.
        chosen = (min(eligible, key=lambda s: (averages[s][1], -averages[s][0], s)) if eligible else
                  max(SLOPES, key=lambda s: (averages[s][0], -averages[s][1], -s)))
        for s, (rec, fpr) in averages.items():
            validation.append(dict(fold=fold, slope=s, development_recall=rec, development_fpr=fpr))
        initial = anchor(x, y, np.isin(drivers, dev))
        settings.append(dict(fold=fold, held_out=held, model=bundle["name"], threshold=threshold,
                             initial_reference=initial, slope=chosen, recall_constraint_met=bool(eligible)))
        ids = np.flatnonzero(drivers == held)
        p = model.predict_proba(x[ids])[:, 1]
        np.testing.assert_allclose(p, [float(fixed[i]["probability"]) for i in ids], atol=1e-12, rtol=0)
        for i, prob, warning, before, after, reason in replay(ids, x[:, 3], p, sequence, gap, initial, threshold, chosen):
            assert reason == "update" or before == after
            assert not (warning and reason == "update")
            predictions.append(dict(row_id=int(i)+1, fold=fold, probability=prob, warning=warning,
                                    reference_before=before, reference_after=after, adaptation_status=reason))
        print(f"Fold {fold} complete, slope {chosen}, validation recall constraint {bool(eligible)}", flush=True)
    predictions.sort(key=lambda r: r["row_id"])
    path = output / "adaptive_predictions.csv"
    write_rows(path, predictions)
    write_rows(output / "development_scores.csv", validation)
    write_rows(output / "calibration_settings.csv", settings)
    results = score(baseline / "selected_predictions.csv", path)
    (output / "comparison.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "Stage_4")
    dest = parser.parse_args().output.resolve()
    if dest.exists():
        parser.error("Choose an unused --output directory")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp, threadpool_limits(limits=1):
        stage = Path(temp) / "results"
        stage.mkdir()
        run(stage)
        stage.rename(dest)
