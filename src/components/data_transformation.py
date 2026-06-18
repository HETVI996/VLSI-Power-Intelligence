import os
import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.exception import VLSIException
from src.logger import logger
from src.utils import save_object


# ── Column definitions ────────────────────────────────────────────────────────
# True input features only — Dynamic_Power_mW and Leakage_Power_mW are
# excluded to prevent data leakage (they sum to Total_Power_mW exactly).
INPUT_FEATURES = [
    "Tech_Node_nm",
    "Supply_Voltage_V",
    "Frequency_MHz",
    "Switching_Activity",
    "Load_Capacitance_fF",
    "Leakage_Current_uA",
    "Temperature_C",
    "Gate_Count",
    "Delay_ns",
]

TARGET_TOTAL_POWER   = "Total_Power_mW"
DROP_COLUMNS         = ["Dynamic_Power_mW", "Leakage_Power_mW", "PDP_pJ", "Power_Class"]


@dataclass
class DataTransformationConfig:
    preprocessor_path: str = os.path.join("artifacts", "preprocessor.pkl")


class DataTransformation:
    def __init__(self):
        self.transformation_config = DataTransformationConfig()

    def get_data_transformer_object(self) -> Pipeline:
        """Build and return a sklearn Pipeline with StandardScaler."""
        try:
            pipeline = Pipeline(steps=[("scaler", StandardScaler())])
            logger.info("Preprocessing pipeline created: StandardScaler")
            return pipeline
        except Exception as e:
            raise VLSIException(e, sys)

    def initiate_data_transformation(
        self, train_path: str, test_path: str
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """
        Apply preprocessing to train and test sets.
        Returns (train_array, test_array, preprocessor_path).

        Each array has shape (n_samples, n_features + 1):
            columns 0..n-1 → scaled features
            last column    → target (Total_Power_mW), unscaled
        """
        logger.info("Starting data transformation")
        try:
            train_df = pd.read_csv(train_path)
            test_df  = pd.read_csv(test_path)

            # ── Features & target ─────────────────────────────────────────────
            X_train = train_df[INPUT_FEATURES]
            y_train = train_df[TARGET_TOTAL_POWER]

            X_test  = test_df[INPUT_FEATURES]
            y_test  = test_df[TARGET_TOTAL_POWER]

            logger.info(
                f"Feature matrix shapes — train: {X_train.shape}, test: {X_test.shape}"
            )

            # ── Fit + transform ───────────────────────────────────────────────
            preprocessor = self.get_data_transformer_object()
            X_train_scaled = preprocessor.fit_transform(X_train)
            X_test_scaled  = preprocessor.transform(X_test)

            # ── Combine features + target into single arrays ──────────────────
            train_arr = np.c_[X_train_scaled, np.array(y_train)]
            test_arr  = np.c_[X_test_scaled,  np.array(y_test)]

            # ── Persist preprocessor ──────────────────────────────────────────
            save_object(self.transformation_config.preprocessor_path, preprocessor)
            logger.info(
                f"Preprocessor saved at {self.transformation_config.preprocessor_path}"
            )

            return train_arr, test_arr, self.transformation_config.preprocessor_path

        except Exception as e:
            raise VLSIException(e, sys)