"""Construct the two baseline candidates and verify their inputs without fitting."""
import sys

import numpy as np
import scipy
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baseline_inputs import verify


def make_baselines(seed=42):
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed)),
        "forest": RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=5,
                                         n_jobs=4, random_state=seed),
    }


if __name__ == "__main__":
    if sys.version_info[:2] != (3, 11) or np.dtype(np.intp).itemsize != 8:
        raise RuntimeError("Expected 64-bit Python 3.11")
    verify()
    for name, estimator in make_baselines().items():
        print(name, "ready", type(estimator).__name__)
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, SciPy {scipy.__version__}, scikit-learn {sklearn.__version__}")
