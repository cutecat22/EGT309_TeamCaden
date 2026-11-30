"""Model definitions: builds the estimators and the parameter values to tune, all from config.yaml."""
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class ModelFactory:
    """Creates a fresh, untrained model plus its tuning grid by name."""

    AVAILABLE = ("logistic_regression", "random_forest", "gradient_boosting")

    def __init__(self, config: dict):
        self.model_settings = config["models"]
        self.random_state = config["random_state"]

    def enabled_models(self) -> list:
        """Names of the models switched on in the config."""
        return [name for name in self.AVAILABLE if self.model_settings[name]["enabled"]]

    def build(self, name: str):
        """Return (estimator, parameter_grid, n_iter) for the named model."""
        if name not in self.AVAILABLE:
            raise ValueError(f"Unknown model '{name}'. Choose from {self.AVAILABLE}")
        settings = self.model_settings[name]
        fixed = dict(settings["fixed"])
        grid = dict(settings["params"])

        if name == "logistic_regression":
            # Linear model: scale the features first so C behaves sensibly.
            estimator = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(random_state=self.random_state, **fixed)),
            ])
            grid = {f"clf__{key}": values for key, values in grid.items()}
        elif name == "random_forest":
            estimator = RandomForestClassifier(random_state=self.random_state, **fixed)
        else:
            estimator = HistGradientBoostingClassifier(random_state=self.random_state, **fixed)
        return estimator, grid, settings["n_iter"]
