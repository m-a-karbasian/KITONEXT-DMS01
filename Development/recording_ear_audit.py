"""Offline recording-level diagnostics. Full-recording P90 uses future observations."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from baseline_inputs import DATA, driver_splits, load_inputs
from check_environment import make_baselines
from ear_window_experiment import make_windows
from score_replay import read_csv
from train_baselines import RESULTS, write_rows


def audit(out):
    features, labels, drivers, _ = load_inputs()
    ear = np.asarray(features)[:, 0]
    y = np.asarray(labels)
    driver = np.asarray(drivers)
    seq = np.array([int(r["sequence_id"]) for r in read_csv(DATA / "frame_index.csv")])
    windows = make_windows(ear)
    valid = np.isfinite(windows[:, 0])
    p90 = np.empty(len(y))
    recordings = []
    for s in np.unique(seq):
        mask = seq == s
        values, truth = ear[mask], y[mask]
        awake, drowsy = values[truth == 0], values[truth == 1]
        p90[mask] = np.percentile(values, 90)
        mixed = bool(len(awake) and len(drowsy))
        recordings.append(dict(sequence=s, driver=driver[mask][0], frames=len(values),
            awake=len(awake), drowsy=len(drowsy), prevalence=truth.mean(),
            median=np.median(values), p90=p90[mask][0],
            median_awake=np.median(awake) if len(awake) else None,
            median_drowsy=np.median(drowsy) if len(drowsy) else None,
            within_auc=roc_auc_score(truth, -values) if mixed else None))
    if np.any(p90 <= 0):
        raise ValueError("Nonpositive recording reference")
    results = []
    for _, dev, test, _ in driver_splits(drivers):
        rows = [r for r in recordings if r["driver"] == test]
        mixed = [r for r in rows if r["within_auc"] is not None]
        train = valid & np.isin(driver, dev)
        held = valid & (driver == test)
        result = dict(driver=test, recordings=len(rows), mixed=len(mixed),
            within_auc=np.mean([r["within_auc"] for r in mixed]),
            p90_prevalence_rho=spearmanr([r["p90"] for r in rows],
                [r["prevalence"] for r in rows]).statistic,
            test_windows=int(held.sum()))
        for name, inputs in (("raw", windows), ("recording_p90", windows / p90[:, None])):
            model = make_baselines()["forest"].fit(inputs[train], y[train])
            prob = model.predict_proba(inputs[held])[:, 1]
            result[name + "_auc"] = roc_auc_score(y[held], prob)
        results.append(result)
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "recordings.csv", recordings)
    write_rows(out / "driver_comparison.csv", results)


if __name__ == "__main__":
    audit(RESULTS / "Recording_EAR_Audit")
