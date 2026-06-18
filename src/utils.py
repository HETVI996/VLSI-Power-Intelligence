import os
import sys
import pickle
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.exception import VLSIException
from src.logger import logger


def save_object(file_path: str, obj):
    """Serialize and save a Python object to disk."""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as f:
            pickle.dump(obj, f)
        logger.info(f"Object saved at: {file_path}")
    except Exception as e:
        raise VLSIException(e, sys)


def load_object(file_path: str):
    """Load a serialized Python object from disk."""
    try:
        with open(file_path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        raise VLSIException(e, sys)


def evaluate_model(y_true, y_pred) -> dict:
    """Return RMSE, MAE and R² for a regression prediction."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    r2   = float(r2_score(y_true, y_pred))
    return {"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 6)}