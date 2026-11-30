"""Evaluation: metrics, confusion matrices and feature importance, saved to the outputs folder."""
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # draw to files only, so it also runs inside Docker
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

logger = logging.getLogger(__name__)


class Evaluator:
    """Scores trained models on train and test data and writes the results to disk."""

    def __init__(self, config: dict, output_dir: Path):
        self.random_state = config["random_state"]
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.rows = []

    def score(self, feature_set: str, trained, X_train, y_train, X_test, y_test) -> dict:
        """Metrics for one model. Train F1 vs CV F1 vs test F1 shows over- or under-fitting."""
        model = trained.estimator
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        row = {
            "feature_set": feature_set,
            "model": trained.name,
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, proba),
            "pr_auc": average_precision_score(y_test, proba),
            "train_f1": f1_score(y_train, model.predict(X_train)),
            "cv_f1": trained.cv_score,
            "fit_seconds": trained.fit_seconds,
        }
        self.rows.append(row)
        logger.info("  %-20s test precision %.3f | recall %.3f | F1 %.3f | ROC-AUC %.3f",
                    trained.name, row["precision"], row["recall"], row["f1"], row["roc_auc"])
        return row

    def plot_confusion_matrices(self, feature_set: str, trained_models: list, X_test, y_test) -> None:
        """One confusion matrix per model, side by side."""
        fig, axes = plt.subplots(1, len(trained_models), figsize=(5 * len(trained_models), 4.2))
        axes = [axes] if len(trained_models) == 1 else list(axes)
        for ax, trained in zip(axes, trained_models):
            ConfusionMatrixDisplay.from_predictions(
                y_test, trained.estimator.predict(X_test), ax=ax, colorbar=False, cmap="Blues",
                display_labels=["No maintenance", "Maintenance"])
            ax.set_title(trained.name)
        fig.suptitle(f"Confusion matrices on the test set ({feature_set})")
        fig.tight_layout()
        fig.savefig(self.output_dir / f"confusion_matrices_{feature_set}.png", dpi=130)
        plt.close(fig)

    def plot_feature_importance(self, feature_set: str, trained, X_test, y_test) -> None:
        """Permutation importance: how much test F1 drops when one feature is shuffled."""
        result = permutation_importance(trained.estimator, X_test, y_test, scoring="f1",
                                        n_repeats=5, random_state=self.random_state, n_jobs=-1)
        importance = pd.Series(result.importances_mean, index=X_test.columns).sort_values()
        fig, ax = plt.subplots(figsize=(7, 4.5))
        importance.plot.barh(ax=ax, color="steelblue")
        ax.set_xlabel("Drop in test F1 when the feature is shuffled")
        ax.set_title(f"Feature importance: {trained.name} ({feature_set})")
        fig.tight_layout()
        fig.savefig(self.output_dir / f"feature_importance_{feature_set}.png", dpi=130)
        plt.close(fig)
        importance.sort_values(ascending=False).to_csv(
            self.output_dir / f"feature_importance_{feature_set}.csv", header=["importance"])

    def save_summary(self, best_params: dict) -> pd.DataFrame:
        """Write the comparison table and the tuned parameters."""
        table = pd.DataFrame(self.rows).round(4)
        table.to_csv(self.output_dir / "model_comparison.csv", index=False)
        with open(self.output_dir / "best_params.json", "w") as handle:
            json.dump(best_params, handle, indent=2, default=str)
        return table
