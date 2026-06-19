import os
import sys
import numpy as np
from dataclasses import dataclass
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score

from src.exception import VLSIException
from src.logger import logger
from src.utils import save_object, evaluate_model


@dataclass
class ModelTrainerConfig:
    target_name: str = "total_power"   # "total_power" or "leakage_power"
    trained_model_path: str = None     # set in __post_init__

    def __post_init__(self):
        if self.trained_model_path is None:
            self.trained_model_path = os.path.join("artifacts", f"model_{self.target_name}.pkl")


class ModelTrainer:
    def __init__(self, target_name: str = "total_power"):
        """
        target_name: short label used for the saved model filename.
        Use "total_power" or "leakage_power".
        """
        self.model_trainer_config = ModelTrainerConfig(target_name=target_name)

    def initiate_model_trainer(
        self, train_array: np.ndarray, test_array: np.ndarray
    ) -> dict:
        """
        Train multiple regression models, select the best by R², run 5-fold CV,
        save the best model to artifacts/model.pkl.

        Returns a dict with results for every model plus best-model details.
        """
        logger.info("Starting model training")
        try:
            # ── Split arrays back into X, y ───────────────────────────────────
            X_train, y_train = train_array[:, :-1], train_array[:, -1]
            X_test,  y_test  = test_array[:, :-1],  test_array[:, -1]

            # ── Model registry ────────────────────────────────────────────────
            models = {
                "Linear Regression":   LinearRegression(),
                "Ridge Regression":    Ridge(alpha=1.0),
                "Decision Tree":       DecisionTreeRegressor(max_depth=10, random_state=42),
                "Random Forest":       RandomForestRegressor(
                                           n_estimators=100, random_state=42, n_jobs=-1
                                       ),
                "Gradient Boosting":   GradientBoostingRegressor(
                                           n_estimators=100, random_state=42
                                       ),
            }

            # ── Train & evaluate each model ───────────────────────────────────
            all_results = {}
            for name, model in models.items():
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                metrics = evaluate_model(y_test, y_pred)
                all_results[name] = {"model": model, **metrics}
                logger.info(
                    f"{name} → R²={metrics['r2']:.4f} | "
                    f"RMSE={metrics['rmse']:.4f} | MAE={metrics['mae']:.4f}"
                )

            # ── Pick best by R² ───────────────────────────────────────────────
            best_name = max(all_results, key=lambda k: all_results[k]["r2"])
            best_entry = all_results[best_name]
            best_model = best_entry["model"]
            best_r2    = best_entry["r2"]

            logger.info(f"Best model: {best_name} with R²={best_r2:.4f}")

            # ── Guard against poor performance ────────────────────────────────
            if best_r2 < 0.80:
                raise VLSIException(
                    f"No model achieved R² >= 0.80. Best was {best_r2:.4f}", sys
                )

            # ── 5-fold cross-validation on best model ─────────────────────────
            X_full = np.vstack([X_train, X_test])
            y_full = np.concatenate([y_train, y_test])

            cv_r2   = cross_val_score(best_model, X_full, y_full, cv=5, scoring="r2")
            cv_rmse = np.sqrt(
                -cross_val_score(
                    best_model, X_full, y_full, cv=5,
                    scoring="neg_mean_squared_error"
                )
            )
            logger.info(
                f"5-Fold CV — R²: {cv_r2.mean():.4f} ± {cv_r2.std():.4f} | "
                f"RMSE: {cv_rmse.mean():.4f} ± {cv_rmse.std():.4f}"
            )

            # ── Save best model ───────────────────────────────────────────────
            save_object(self.model_trainer_config.trained_model_path, best_model)
            logger.info(
                f"Best model saved at {self.model_trainer_config.trained_model_path}"
            )

            # ── Build summary report ──────────────────────────────────────────
            report = {
                "all_models": {
                    k: {"r2": v["r2"], "rmse": v["rmse"], "mae": v["mae"]}
                    for k, v in all_results.items()
                },
                "best_model_name": best_name,
                "best_model_r2":   best_r2,
                "best_model_rmse": best_entry["rmse"],
                "best_model_mae":  best_entry["mae"],
                "cv_r2_mean":      round(float(cv_r2.mean()),  4),
                "cv_r2_std":       round(float(cv_r2.std()),   4),
                "cv_rmse_mean":    round(float(cv_rmse.mean()), 4),
                "cv_rmse_std":     round(float(cv_rmse.std()),  4),
            }
            return report

        except Exception as e:
            raise VLSIException(e, sys)