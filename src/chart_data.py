import os
import pandas as pd
import numpy as np

DATA_PATH = os.path.join("data", "vlsi_dataset_15000_1.csv")

# Feature -> display config
FEATURES = {
    "tech_node_nm":        {"column": "Tech_Node_nm",        "label": "Tech node (nm)",     "unit": "nm"},
    "supply_voltage_v":    {"column": "Supply_Voltage_V",    "label": "Supply voltage (V)", "unit": "V"},
    "frequency_mhz":       {"column": "Frequency_MHz",       "label": "Frequency (MHz)",    "unit": "MHz"},
    "switching_activity":  {"column": "Switching_Activity",  "label": "Switching activity", "unit": ""},
    "load_capacitance_ff": {"column": "Load_Capacitance_fF", "label": "Load cap (fF)",      "unit": "fF"},
    "leakage_current_ua":  {"column": "Leakage_Current_uA",  "label": "Leakage (µA)",       "unit": "µA"},
    "temperature_c":       {"column": "Temperature_C",       "label": "Temperature (°C)",   "unit": "°C"},
    "gate_count":          {"column": "Gate_Count",          "label": "Gate count",         "unit": ""},
}

TARGET_COL = "Total_Power_mW"
N_BINS = 10


def get_chart_data() -> dict:
    """
    Reads the FULL dataset CSV (all 15,000 rows) fresh from disk every call,
    bins each feature into N_BINS buckets, and returns the mean Total_Power_mW
    per bucket. No hardcoded numbers — always reflects current data/*.csv.
    """
    df = pd.read_csv(DATA_PATH)

    result = {}
    for key, cfg in FEATURES.items():
        col = cfg["column"]
        bins = pd.cut(df[col], bins=N_BINS)
        grouped = df.groupby(bins, observed=True)[TARGET_COL].agg(["mean", "count"])

        xs = [round((interval.left + interval.right) / 2, 2) for interval in grouped.index]
        ys = [round(v, 2) for v in grouped["mean"].values]
        counts = [int(c) for c in grouped["count"].values]

        result[key] = {
            "label": cfg["label"],
            "unit": cfg["unit"],
            "xs": xs,
            "ys": ys,
            "counts": counts,
        }

    return result