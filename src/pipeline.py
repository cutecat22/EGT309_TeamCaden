"""The end-to-end pipeline: ingest -> split -> preprocess -> train/tune -> evaluate -> save."""
import logging
from pathlib import Path

import joblib

from evaluator import Evaluator
from ingestion import DataIngestion
from models import ModelFactory
from preprocessing import Preprocessor, time_based_split
from trainer import Trainer

logger = logging.getLogger(__name__)


class Pipeline:
    """Runs every stage using the settings in config.yaml (plus optional command-line overrides)."""

    def __init__(self, config: dict, project_root: Path, models=None, feature_sets=None, tune=True):
        self.config = config
        self.root = project_root
        self.feature_sets = feature_sets or config["run_feature_sets"]
        self.tune = tune
        self.factory = ModelFactory(config)
        self.model_names = models or self.factory.enabled_models()
        self.trainer = Trainer(config, self.factory)
        self.evaluator = Evaluator(config, project_root / config["paths"]["output_dir"])
        self.model_dir = project_root / config["paths"]["saved_model_dir"]

    def run(self):
        cfg = self.config
        target = cfg["data"]["target"]

        df = DataIngestion(cfg, self.root).load()
        train_df, test_df = time_based_split(df, cfg["data"]["time_column"], cfg["split"]["test_size"])
        logger.info("Train rows: %d | Test rows: %d | Positive rate train %.3f, test %.3f",
                    len(train_df), len(test_df), train_df[target].mean(), test_df[target].mean())
        y_train, y_test = train_df[target], test_df[target]

        best_params = {}
        self.model_dir.mkdir(parents=True, exist_ok=True)
        for feature_set in self.feature_sets:
            logger.info("=== Feature set: %s ===", feature_set)
            prep = Preprocessor(cfg, cfg["feature_sets"][feature_set])
            X_train = prep.fit_transform(train_df)
            X_test = prep.transform(test_df)
            logger.info("Features (%d): %s", X_train.shape[1], list(X_train.columns))

            trained_models = [self.trainer.train(name, X_train, y_train, self.tune)
                              for name in self.model_names]
            for trained in trained_models:
                self.evaluator.score(feature_set, trained, X_train, y_train, X_test, y_test)
            best_params[feature_set] = {t.name: t.best_params for t in trained_models}
            self.evaluator.plot_confusion_matrices(feature_set, trained_models, X_test, y_test)

            best = self._pick_best(trained_models, feature_set)
            self.evaluator.plot_feature_importance(feature_set, best, X_test, y_test)

            path = self.model_dir / f"best_model_{feature_set}.joblib"
            joblib.dump({"preprocessor": prep, "model": best.estimator, "model_name": best.name,
                         "feature_set": feature_set, "features": list(X_train.columns)}, path, compress=3)
            logger.info("Best model for %s: %s -> saved to %s", feature_set, best.name, path.relative_to(self.root))

        table = self.evaluator.save_summary(best_params)
        logger.info("Finished. Results are in %s", self.evaluator.output_dir.relative_to(self.root))
        return table

    def _pick_best(self, trained_models: list, feature_set: str):
        """Pick the winner by cross-validation F1 (training data only), never by the test set.

        If tuning is switched off there are no CV scores, so fall back to test F1.
        """
        if self.tune and self.config["tuning"]["enabled"]:
            return max(trained_models, key=lambda t: t.cv_score)
        test_f1 = {r["model"]: r["f1"] for r in self.evaluator.rows if r["feature_set"] == feature_set}
        return max(trained_models, key=lambda t: test_f1[t.name])
