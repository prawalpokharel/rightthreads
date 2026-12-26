"""Search for the best settings of a classifier, with worker processes.

scikit-learn tries every combination in five folds. joblib starts one worker
process for each CPU, and gradient boosting uses OpenMP threads inside each.
"""

from __future__ import annotations

import argparse

from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV

SETTINGS = {
    "learning_rate": [0.05, 0.1],
    "max_leaf_nodes": [15, 31, 63],
    "l2_regularization": [0.0, 1.0],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--rows", type=int, default=20_000, help="rows of the made-up table")
    args = parser.parse_args()

    features, target = make_classification(
        n_samples=args.rows, n_features=40, n_informative=12, flip_y=0.05, random_state=0
    )
    model = HistGradientBoostingClassifier(early_stopping=False, random_state=0)
    search = GridSearchCV(model, SETTINGS, scoring="roc_auc", cv=5, n_jobs=-1)
    search.fit(features, target)
    best = ", ".join(f"{name} {value}" for name, value in search.best_params_.items())
    print(f"best ROC AUC {search.best_score_:.4f} with {best}")


if __name__ == "__main__":
    main()
