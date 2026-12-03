"""D12 risk-coverage analysis of the per-frame uncertainty score.

For each pre-set uncertainty cut-off (fixed in advance, not derived from test data),
keep only frames with uncertainty below the cut-off and score the decisions on them.
Inputs are the saved held-out predictions in Testing & Results/Final; labels are used
only for scoring. The 1.0 row keeps every frame and must equal the Final metrics.

Run: .\\.python311\\tools\\python.exe Development/uncertainty_analysis.py [--final DIR] [--output DIR]
"""
import argparse
import json
import tempfile
from pathlib import Path
from statistics import mean

import numpy as np

from score_replay import PREPARED, metrics, read_csv
from train_baselines import RESULTS, write_rows

CUTOFFS = (1.0, 0.7, 0.6, 0.5, 0.4, 0.3)
ARMS = {"fixed": "fixed_predictions.csv", "adaptive_on": "forced_on_predictions.csv"}


def run(final, out):
    index = list(read_csv(PREPARED / "frame_index.csv"))
    driver = np.array([r["driver_id"] for r in index])
    label = np.array([int(r["label"]) for r in index])
    per_driver, summary = [], []
    for arm, name in ARMS.items():
        rows = {int(r["row_id"]): r for r in read_csv(final / name)}
        prob = np.array([float(rows[int(r["row_id"])]["probability"]) for r in index])
        warn = np.array([int(rows[int(r["row_id"])]["warning"]) for r in index])
        unc = np.array([float(rows[int(r["row_id"])]["uncertainty"]) for r in index])
        for cut in CUTOFFS:
            keep_all = unc <= cut if cut >= 1.0 else unc < cut
            drv_rows = []
            for d in sorted(set(driver)):
                m = driver == d
                k = keep_all & m
                met = metrics(list(zip(label[k].tolist(), warn[k].tolist(), prob[k].tolist()))) if k.any() else {}
                rejected = m & ~keep_all
                drv_rows.append(dict(arm=arm, cutoff=cut, driver=d, coverage=float(k.sum() / m.sum()), kept=int(k.sum()),
                                     error_rate=float(np.mean(warn[k] != label[k])) if k.any() else None,
                                     rejected_error_rate=float(np.mean(warn[rejected] != label[rejected])) if rejected.any() else None,
                                     recall=met.get("recall"), fpr=met.get("fpr"), precision=met.get("precision"),
                                     macro_f1=met.get("macro_f1")))
            per_driver += drv_rows
            row = dict(arm=arm, cutoff=cut)
            for key in ("coverage", "error_rate", "rejected_error_rate", "recall", "fpr", "precision", "macro_f1"):
                vals = [r[key] for r in drv_rows if r[key] is not None]
                row[key] = mean(vals) if vals else None
                row[f"{key}_drivers"] = len(vals)
            k = keep_all
            row["pooled_coverage"] = float(k.mean())
            row["pooled_error_rate"] = float(np.mean(warn[k] != label[k]))
            summary.append(row)

    # The keep-everything row must reproduce the Final evaluation exactly.
    final_avg = json.loads((final / "Evaluation" / "metrics.json").read_text())
    for arm, key in (("fixed", "fixed"), ("adaptive_on", "forced_on")):
        top = next(r for r in summary if r["arm"] == arm and r["cutoff"] == 1.0)
        ref = final_avg[key]["equal_driver_mean"]
        for m in ("recall", "fpr", "macro_f1"):
            if not np.isclose(top[m], ref[m]):
                raise AssertionError(f"{arm} {m}: {top[m]} vs Final {ref[m]}")
        cov = [r["coverage"] for r in summary if r["arm"] == arm]
        if any(b > a + 1e-12 for a, b in zip(cov, cov[1:])):
            raise AssertionError("Coverage must not increase as the cut-off falls")

    write_rows(out / "risk_coverage.csv", summary)
    write_rows(out / "risk_coverage_per_driver.csv", per_driver)
    (out / "config.json").write_text(json.dumps(dict(cutoffs=CUTOFFS, arms=ARMS, rule="keep frames with uncertainty < cut-off (all frames at 1.0)",
                                                     note="Equal-driver means; cut-offs fixed before analysis."), indent=2), encoding="utf-8")
    print(f"{'arm':12} {'cut':>4} {'coverage':>9} {'error':>7} {'rej.err':>8} {'recall':>7} {'FPR':>7} {'mF1':>7}")
    for r in summary:
        rej = f"{r['rejected_error_rate']:8.3f}" if r["rejected_error_rate"] is not None else "       -"
        print(f"{r['arm']:12} {r['cutoff']:4.1f} {r['coverage']:9.3f} {r['error_rate']:7.3f} {rej} "
              f"{r['recall']:7.3f} {r['fpr']:7.3f} {r['macro_f1']:7.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final", type=Path, default=RESULTS / "Final")
    parser.add_argument("--output", type=Path, default=RESULTS / "Uncertainty")
    args = parser.parse_args()
    dest = args.output.resolve()
    if dest.exists():
        parser.error("Choose an unused --output directory")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "results"
        stage.mkdir()
        run(args.final.resolve(), stage)
        stage.rename(dest)
