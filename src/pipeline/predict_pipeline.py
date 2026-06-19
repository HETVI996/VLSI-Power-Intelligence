import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass

from src.exception import VLSIException
from src.logger import logger
from src.utils import load_object
from src.components.data_transformation import INPUT_FEATURES


@dataclass
class PredictPipelineConfig:
    model_path:        str
    preprocessor_path: str


class PredictPipeline:
    def __init__(self, target_name: str = "total_power"):
        """
        target_name: "total_power" (default) or "leakage_power".
        Loads the matching model_<target_name>.pkl / preprocessor_<target_name>.pkl.
        """
        self.config = PredictPipelineConfig(
            model_path=f"artifacts/model_{target_name}.pkl",
            preprocessor_path=f"artifacts/preprocessor_{target_name}.pkl",
        )

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """
        Accept a DataFrame with INPUT_FEATURES columns,
        apply the saved preprocessor, and return predictions in mW.
        """
        try:
            model       = load_object(self.config.model_path)
            preprocessor = load_object(self.config.preprocessor_path)

            features_scaled = preprocessor.transform(features[INPUT_FEATURES])
            predictions     = model.predict(features_scaled)

            logger.info(f"Prediction made for {len(predictions)} sample(s)")
            return predictions

        except Exception as e:
            raise VLSIException(e, sys)


class CustomData:
    """Helper to collect one circuit's parameters and convert to DataFrame."""

    def __init__(
        self,
        tech_node_nm:        float,
        supply_voltage_v:    float,
        frequency_mhz:       float,
        switching_activity:  float,
        load_capacitance_ff: float,
        leakage_current_ua:  float,
        temperature_c:       float,
        gate_count:          int,
        delay_ns:            float,
    ):
        self.tech_node_nm        = tech_node_nm
        self.supply_voltage_v    = supply_voltage_v
        self.frequency_mhz       = frequency_mhz
        self.switching_activity  = switching_activity
        self.load_capacitance_ff = load_capacitance_ff
        self.leakage_current_ua  = leakage_current_ua
        self.temperature_c       = temperature_c
        self.gate_count          = gate_count
        self.delay_ns            = delay_ns

    def get_data_as_dataframe(self) -> pd.DataFrame:
        data = {
            "Tech_Node_nm":        [self.tech_node_nm],
            "Supply_Voltage_V":    [self.supply_voltage_v],
            "Frequency_MHz":       [self.frequency_mhz],
            "Switching_Activity":  [self.switching_activity],
            "Load_Capacitance_fF": [self.load_capacitance_ff],
            "Leakage_Current_uA":  [self.leakage_current_ua],
            "Temperature_C":       [self.temperature_c],
            "Gate_Count":          [self.gate_count],
            "Delay_ns":            [self.delay_ns],
        }
        return pd.DataFrame(data)