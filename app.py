import pandas as pd
from flask import Flask, request, render_template, jsonify
from src.pipeline.train_pipeline import TrainPipeline
from src.pipeline.predict_pipeline import PredictPipeline, CustomData
from src.components.data_transformation import INPUT_FEATURES
from src.chart_data import get_chart_data
from src.logger import logger
from src.exception import VLSIException

app = Flask(__name__)

DELAY_NS_DEFAULT = 6.2  # dataset mean — Delay_ns removed from the single-entry form


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        tech_node_nm        = float(request.form["tech_node_nm"])
        supply_voltage_v    = float(request.form["supply_voltage_v"])
        frequency_mhz       = float(request.form["frequency_mhz"])
        switching_activity  = float(request.form["switching_activity"])
        load_capacitance_ff = float(request.form["load_capacitance_ff"])
        leakage_current_ua  = float(request.form["leakage_current_ua"])
        temperature_c       = float(request.form["temperature_c"])
        gate_count          = int(request.form["gate_count"])

        data = CustomData(
            tech_node_nm        = tech_node_nm,
            supply_voltage_v    = supply_voltage_v,
            frequency_mhz       = frequency_mhz,
            switching_activity  = switching_activity,
            load_capacitance_ff = load_capacitance_ff,
            leakage_current_ua  = leakage_current_ua,
            temperature_c       = temperature_c,
            gate_count          = gate_count,
            delay_ns            = DELAY_NS_DEFAULT,
        )

        df          = data.get_data_as_dataframe()
        pipeline    = PredictPipeline()
        prediction  = pipeline.predict(df)[0]
        power_class = "HIGH" if prediction >= 64 else "LOW"

        user_inputs = {
            "tech_node_nm":        tech_node_nm,
            "supply_voltage_v":    supply_voltage_v,
            "frequency_mhz":       frequency_mhz,
            "switching_activity":  switching_activity,
            "load_capacitance_ff": load_capacitance_ff,
            "leakage_current_ua":  leakage_current_ua,
            "temperature_c":       temperature_c,
            "gate_count":          gate_count,
        }

        logger.info(f"Prediction: {prediction:.2f} mW → {power_class}")
        return render_template(
            "index.html",
            prediction  = round(prediction, 2),
            power_class = power_class,
            user_inputs = user_inputs,
        )

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return render_template("index.html", error=str(e))


@app.route("/chart-data", methods=["GET"])
def chart_data():
    """
    Reads the FULL CSV fresh from disk on every call and returns binned
    feature-vs-power data as JSON. The frontend fetches this once via JS —
    no values are hardcoded in the template.
    """
    try:
        return jsonify(get_chart_data())
    except Exception as e:
        logger.error(f"Chart data error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/predict-csv", methods=["POST"])
def predict_csv():
    """
    Accept an uploaded CSV with many circuits, run every row through the
    model, and return a results table + one chart comparing the uploaded
    circuits against the dataset's average power trend (binned by Tech_Node_nm).
    """
    try:
        file = request.files.get("csv_file")
        if file is None or file.filename == "":
            return render_template("index.html", csv_error="No file selected.")

        if not file.filename.lower().endswith(".csv"):
            return render_template("index.html", csv_error="Please upload a .csv file.")

        df = pd.read_csv(file)

        # ── Validate required columns ───────────────────────────────────────
        missing = [c for c in INPUT_FEATURES if c not in df.columns and c != "Delay_ns"]
        if missing:
            return render_template(
                "index.html",
                csv_error=f"CSV is missing required column(s): {', '.join(missing)}",
            )

        # Fill Delay_ns with the dataset default if the uploaded CSV doesn't have it
        if "Delay_ns" not in df.columns:
            df["Delay_ns"] = DELAY_NS_DEFAULT

        # ── Predict for every row ───────────────────────────────────────────
        pipeline = PredictPipeline()
        predictions = pipeline.predict(df[INPUT_FEATURES])

        df["Predicted_Power_mW"] = predictions.round(2)
        df["Power_Class"] = ["HIGH" if p >= 64 else "LOW" for p in predictions]

        logger.info(f"Bulk CSV prediction: {len(df)} rows processed")

        # ── Build table rows for the template ───────────────────────────────
        table_columns = INPUT_FEATURES + ["Predicted_Power_mW", "Power_Class"]
        table_rows = df[table_columns].to_dict(orient="records")

        # ── Build chart data: uploaded rows plotted against Tech_Node_nm ────
        chart_points = [
            {"x": round(row["Tech_Node_nm"], 2), "y": round(row["Predicted_Power_mW"], 2)}
            for row in table_rows
        ]

        summary = {
            "count": len(df),
            "avg_power": round(float(predictions.mean()), 2),
            "max_power": round(float(predictions.max()), 2),
            "min_power": round(float(predictions.min()), 2),
            "high_count": int((df["Power_Class"] == "HIGH").sum()),
            "low_count": int((df["Power_Class"] == "LOW").sum()),
        }

        return render_template(
            "index.html",
            csv_table=table_rows,
            csv_columns=table_columns,
            csv_chart_points=chart_points,
            csv_summary=summary,
        )

    except Exception as e:
        logger.error(f"Bulk CSV prediction error: {e}")
        return render_template("index.html", csv_error=str(e))


@app.route("/train", methods=["GET"])
def train():
    try:
        pipeline = TrainPipeline()
        report   = pipeline.run()
        return jsonify({"status": "success", "report": report})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)