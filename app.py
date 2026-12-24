# Import standard libraries and Flask web framework tools
import json
import os

# joblib loads our saved machine learning model; pandas turns booking input into a table row
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

# Find the project root folder, artifacts folder (JSON + charts), and models folder (.joblib)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Start the Flask web app and reload HTML templates automatically when edited
app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True


def load_json_artifact(filename):
    """Read a pre-computed JSON summary file from the artifacts folder."""
    path = os.path.join(ARTIFACTS_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# Load all Phase 1-3 JSON summaries and the trained ML pipeline once when the server starts.
# Notice: MODEL_PIPELINE already contains StandardScaler (for numbers) + OneHotEncoder (for text categories)
# + Stacking Ensemble, so raw booking inputs are scaled and encoded automatically before prediction.
PHASE1_SUMMARY = load_json_artifact("phase1_summary.json")
PHASE2_SUMMARY = load_json_artifact("phase2_summary.json")
PHASE3_SUMMARY = load_json_artifact("phase3_summary.json")
OVERVIEW_CHARTS = load_json_artifact("overview_charts_summary.json")
MODEL_PIPELINE = joblib.load(os.path.join(MODELS_DIR, "best_cancellation_model.joblib"))

# Exact column order expected by the trained ML pipeline
MODEL_FEATURES = PHASE3_SUMMARY["numerical_features"] + PHASE3_SUMMARY["categorical_features"]


def get_risk_profile(probability_pct):
    """Turn cancellation chance (%) into a clear risk badge and simple hotel action."""
    if probability_pct > 65.0:
        return {
            "risk_level": "High Risk",
            "risk_tier": "high",
            "recommended_action": "Ask for a 25% advance deposit and send an SMS reminder 72 hours before check-in.",
        }
    if probability_pct >= 35.0:
        return {
            "risk_level": "Medium Risk",
            "risk_tier": "medium",
            "recommended_action": "Send an automatic reminder and offer a free room upgrade at check-in.",
        }
    return {
        "risk_level": "Low Risk",
        "risk_tier": "low",
        "recommended_action": "Use the normal booking confirmation process.",
    }


@app.route("/")
def index():
    """Render the main web page with all pre-computed dashboard numbers and chart data."""
    return render_template(
        "index.html",
        phase1=PHASE1_SUMMARY,
        phase2=PHASE2_SUMMARY,
        phase3=PHASE3_SUMMARY,
        overview_charts=OVERVIEW_CHARTS,
    )


@app.route("/health")
def health():
    """Health check endpoint used by hosting platforms to confirm the server is live."""
    return jsonify({"status": "ok", "model": PHASE3_SUMMARY["best_model"]["name"]})


@app.route("/artifacts/<path:filename>")
def serve_artifact(filename):
    """Serve saved matplotlib chart PNGs from the artifacts folder."""
    return send_from_directory(ARTIFACTS_DIR, filename)


@app.route("/predict", methods=["POST"])
def predict():
    """Take one booking's details as JSON and return predicted cancellation risk and hotel action."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON payload."}), 400

    try:
        # Clean numeric inputs so negative or missing numbers do not break the model
        lead_time = max(0, float(payload.get("lead_time", 0)))
        total_guests = max(1, float(payload.get("total_guests", 2)))
        total_nights = max(0, float(payload.get("total_nights", 2)))
        adr = max(0.0, float(payload.get("adr", 100.0)))
        previous_cancellations = max(0, float(payload.get("previous_cancellations", 0)))
        prev_not_canceled = max(0, float(payload.get("previous_bookings_not_canceled", 0)))
        room_changed = 1 if int(payload.get("room_changed", 0)) == 1 else 0
        special_requests = max(0, float(payload.get("total_of_special_requests", 0)))
        booking_changes = max(0, float(payload.get("booking_changes", 0)))
        is_repeated_guest = 1 if int(payload.get("is_repeated_guest", 0)) == 1 else 0

        # Compute past cancellation ratio using the exact same formula from Phase 1 feature engineering
        prev_cancel_ratio = previous_cancellations / (
            previous_cancellations + prev_not_canceled + 1e-5
        )

        # Build one clean row matching the training columns
        record = {
            "lead_time": lead_time,
            "total_guests": total_guests,
            "total_nights": total_nights,
            "previous_cancellations": previous_cancellations,
            "prev_cancel_ratio": prev_cancel_ratio,
            "room_changed": room_changed,
            "adr": adr,
            "total_of_special_requests": special_requests,
            "booking_changes": booking_changes,
            "is_repeated_guest": is_repeated_guest,
            "hotel": str(payload.get("hotel", "City Hotel")),
            "deposit_type": str(payload.get("deposit_type", "No Deposit")),
            "reserved_room_type": str(payload.get("reserved_room_type", "A")),
            "market_segment": str(payload.get("market_segment", "Online TA")),
            "distribution_channel": str(payload.get("distribution_channel", "TA/TO")),
            "customer_type": str(payload.get("customer_type", "Transient")),
        }
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid booking input value: {exc}"}), 400

    # Put the single booking into a 1-row DataFrame and run the full ML pipeline
    input_df = pd.DataFrame([record])[MODEL_FEATURES]
    cancel_prob = float(MODEL_PIPELINE.predict_proba(input_df)[0][1])
    probability_pct = round(cancel_prob * 100.0, 2)
    estimated_revenue_at_risk = round(adr * total_nights, 2)
    profile = get_risk_profile(probability_pct)

    # Return probability, risk badge, revenue at risk, and suggested hotel action
    return jsonify(
        {
            "cancellation_probability": round(cancel_prob, 4),
            "cancellation_probability_pct": probability_pct,
            "predicted_label": 1 if cancel_prob >= 0.5 else 0,
            "risk_level": profile["risk_level"],
            "risk_tier": profile["risk_tier"],
            "estimated_revenue_at_risk": estimated_revenue_at_risk,
            "recommended_action": profile["recommended_action"],
            "model_used": PHASE3_SUMMARY["best_model"]["name"],
        }
    )


if __name__ == "__main__":
    # Use cloud PORT if deployed online (e.g. Railway), otherwise run locally on port 5050
    port = int(os.environ.get("PORT", 5050))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    app.run(host=host, port=port, debug=False, threaded=True)
