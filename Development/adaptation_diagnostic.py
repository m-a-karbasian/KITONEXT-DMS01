"""Development-only diagnostic: does input rescaling change ranking quality (AUROC)?

For every outer fold and inner split, the validation driver is a development
driver; the held-out test driver is never touched. Writes
Testing & Results/Final/adaptation_auroc_diagnostic.csv.
"""
import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import dms_system as d
from baseline_inputs import driver_splits
from score_replay import read_csv
from train_baselines import RESULTS, write_rows

CANDIDATES = [(0.05, 0.005), (0.15, 0.005), (0.15, 0.02)]


def main():
    c = d.Corpus()
    raw = {r["driver"]: float(r["threshold"]) for r in read_csv(RESULTS / "EAR_Window_30/comparison.csv")
           if r["variant"] == "raw30"}
    warm = {r["driver"]: float(r["forest_threshold"]) for r in read_csv(RESULTS / "Stage_3/baseline_comparison.csv")}
    rows = []
    for fold, dev, test, inner in driver_splits(c.drivers):
        for train, val in inner:
            def thr(idx):
                return np.where(c.ready[idx], raw[test], warm[test])

            values = []
            for held in train:
                w, f = c.fit([x for x in train if x != held])
                j = np.flatnonzero(c.drivers == held)
                values += c.eligible_statistics(j, c.tables(j, w, f, scales=[1.0])[0][0], thr(j))
            prior = float(np.mean(values))
            idx = np.flatnonzero(c.drivers == val)
            w, f = c.fit(train)
            probs, _ = c.tables(idx, w, f)
            ready, y = c.ready[idx], c.y[idx]
            base = probs[d.SCALES.index(1.0)]
            own = c.eligible_statistics(idx, base, thr(idx))
            row = dict(fold=fold, test_driver=test, validation_driver=val, prior=prior,
                       validation_eligible_mean=float(np.mean(own)),
                       auroc_off=roc_auc_score(y[ready], base[ready]))
            for bound, rate in CANDIDATES:
                rec = d.replay(c, idx, probs, thr(idx), prior, bound, rate)
                p = np.array([r["probability"] for r in rec])
                row[f"auroc_b{bound}_r{rate}"] = roc_auc_score(y[ready], p[ready])
                row[f"mean_scale_b{bound}_r{rate}"] = float(np.mean([r["scale"] for r in rec]))
            rows.append(row)
            print(fold, val, round(row["auroc_off"], 4), round(row["auroc_b0.05_r0.005"], 4), flush=True)
    write_rows(RESULTS / "Final" / "adaptation_auroc_diagnostic.csv", rows)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
