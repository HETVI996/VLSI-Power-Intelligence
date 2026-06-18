import os
import sys
import pandas as pd
from dataclasses import dataclass
from sklearn.model_selection import train_test_split

from src.exception import VLSIException
from src.logger import logger


@dataclass
class DataIngestionConfig:
    raw_data_path: str   = os.path.join("artifacts", "raw.csv")
    train_data_path: str = os.path.join("artifacts", "train.csv")
    test_data_path: str  = os.path.join("artifacts", "test.csv")


class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self) -> tuple[str, str]:
        """
        Read raw CSV, split into train/test (80/20), save all three to artifacts/.
        Returns (train_path, test_path).
        """
        logger.info("Starting data ingestion")
        try:
            # ── Load ──────────────────────────────────────────────────────────
            df = pd.read_csv(os.path.join("data", "vlsi_dataset_15000_1.csv"))
            logger.info(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

            # ── Drop Circuit_ID (not a feature) ───────────────────────────────
            df.drop(columns=["Circuit_ID"], inplace=True)

            # ── Save raw ──────────────────────────────────────────────────────
            os.makedirs(os.path.dirname(self.ingestion_config.raw_data_path), exist_ok=True)
            df.to_csv(self.ingestion_config.raw_data_path, index=False)
            logger.info(f"Raw data saved at {self.ingestion_config.raw_data_path}")

            # ── Train / test split ────────────────────────────────────────────
            train_set, test_set = train_test_split(df, test_size=0.2, random_state=42)
            train_set.to_csv(self.ingestion_config.train_data_path, index=False)
            test_set.to_csv(self.ingestion_config.test_data_path,  index=False)
            logger.info(
                f"Train/test split done — train: {len(train_set)}, test: {len(test_set)}"
            )

            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path,
            )

        except Exception as e:
            raise VLSIException(e, sys)