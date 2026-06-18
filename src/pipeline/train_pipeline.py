import sys
from src.exception import VLSIException
from src.logger import logger
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer


class TrainPipeline:
    def run(self) -> dict:
        """
        Execute the full training pipeline:
          1. Data Ingestion   → raw / train / test CSVs saved in artifacts/
          2. Data Transformation → preprocessor.pkl saved in artifacts/
          3. Model Training   → model.pkl saved in artifacts/
        Returns the model report dict.
        """
        try:
            logger.info("=" * 60)
            logger.info("TRAINING PIPELINE STARTED")
            logger.info("=" * 60)

            # ── Step 1: Data Ingestion ─────────────────────────────────────
            logger.info("Step 1/3 — Data Ingestion")
            data_ingestion = DataIngestion()
            train_path, test_path = data_ingestion.initiate_data_ingestion()

            # ── Step 2: Data Transformation ───────────────────────────────
            logger.info("Step 2/3 — Data Transformation")
            data_transformation = DataTransformation()
            train_arr, test_arr, preprocessor_path = (
                data_transformation.initiate_data_transformation(train_path, test_path)
            )

            # ── Step 3: Model Training ────────────────────────────────────
            logger.info("Step 3/3 — Model Training")
            model_trainer = ModelTrainer()
            report = model_trainer.initiate_model_trainer(train_arr, test_arr)

            logger.info("=" * 60)
            logger.info("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
            logger.info(f"Best model  : {report['best_model_name']}")
            logger.info(f"R²          : {report['best_model_r2']}")
            logger.info(f"RMSE        : {report['best_model_rmse']} mW")
            logger.info(f"CV R²       : {report['cv_r2_mean']} ± {report['cv_r2_std']}")
            logger.info("=" * 60)

            return report

        except Exception as e:
            logger.error("Training pipeline failed")
            raise VLSIException(e, sys)