"""Training and tuning: fits each model, searching its parameters with time-ordered cross-validation."""
import logging
import time
from dataclasses import dataclass
from math import prod

from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from models import ModelFactory

logger = logging.getLogger(__name__)


@dataclass
class TrainedModel:
    """A fitted model with what the search found out about it."""
    name: str
    estimator: object
    best_params: dict
    cv_score: float          # mean cross-validated score on the training data
    fit_seconds: float


class Trainer:
    """Trains one model at a time, with or without hyperparameter tuning."""

    def __init__(self, config: dict, factory: ModelFactory):
        self.tuning = config["tuning"]
        self.random_state = config["random_state"]
        self.factory = factory

    def train(self, name: str, X_train, y_train, tune: bool = True) -> TrainedModel:
        """Fit the named model. With tuning, pick the best parameters by cross-validated F1."""
        estimator, grid, n_iter = self.factory.build(name)
        start = time.time()

        if tune and self.tuning["enabled"]:
            n_iter = min(n_iter, prod(len(v) for v in grid.values()))   # never more than the grid holds
            # Time-ordered folds: each fold validates on rows that come AFTER its training rows.
            search = RandomizedSearchCV(
                estimator, grid, n_iter=n_iter,
                cv=TimeSeriesSplit(n_splits=self.tuning["cv_splits"]),
                scoring=self.tuning["scoring"], n_jobs=self.tuning["n_jobs"],
                random_state=self.random_state, refit=True,
            )
            search.fit(X_train, y_train)
            fitted, params, score = search.best_estimator_, search.best_params_, float(search.best_score_)
        else:
            fitted = estimator.fit(X_train, y_train)
            params, score = {}, float("nan")

        seconds = time.time() - start
        logger.info("  %-20s trained in %.1fs | CV %s = %.3f | params %s",
                    name, seconds, self.tuning["scoring"], score, params)
        return TrainedModel(name, fitted, params, score, seconds)
