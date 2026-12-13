"""
app.py  —  Flask REST API for Crop Recommendation System
─────────────────────────────────────────────────────────
Supports 3 input modes:
  1. Simple  — soil type + climate sliders + season
  2. Kit     — Low/Med/High NPK + pH strip + season
  3. Expert  — exact numeric values (N, P, K, pH, temp, humidity, rainfall)

Endpoints:
  GET  /              → health check
  POST /predict       → unified prediction (all 3 modes)
  POST /predict/simple  → simple mode
  POST /predict/kit     → soil kit mode
  POST /predict/expert  → expert / lab values mode
  GET  /crops         → list all 22 supported crops

Run:
  python app.py

Example curl (expert mode):
  curl -X POST http://localhost:5000/predict/expert \\
    -H "Content-Type: application/json" \\
    -d '{"N":90,"P":42,"K":43,"temperature":20.8,"humidity":82,"ph":6.5,"rainfall":202}'

Example curl (simple mode):
  curl -X POST http://localhost:5000/predict/simple \\
    -H "Content-Type: application/json" \\
    -d '{"soil_type":"black","temperature_level":"warm","rainfall_level":"medium","humidity_level":"moderate","season":"kharif"}'

Example curl (kit mode):
  curl -X POST http://localhost:5000/predict/kit \\
    -H "Content-Type: application/json" \\
    -d '{"N_level":"high","P_level":"medium","K_level":"medium","ph_level":"neutral","season":"kharif"}'
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import os

app = Flask(__name__)
CORS(app)

# ── Load model artifacts ──────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "../model")
model  = joblib.load(f"{MODEL_DIR}/crop_model.pkl")
scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")
le     = joblib.load(f"{MODEL_DIR}/label_encoder.pkl")

FEATURE_NAMES  = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
FEATURE_RANGES = {
    "N":           (0,   140,  "kg/ha"),
    "P":           (5,   145,  "kg/ha"),
    "K":           (5,   205,  "kg/ha"),
    "temperature": (8,   44,   "°C"),
    "humidity":    (14,  100,  "%"),
    "ph":          (3.5, 9.5,  ""),
    "rainfall":    (20,  300,  "mm"),
}

CROP_INFO = {
    "rice":        {"season": "Kharif",  "states": "West Bengal, UP, Punjab",           "tip": "Ensure standing water. Transplant 25–30 day old seedlings. Apply DAP at basal dose."},
    "maize":       {"season": "Kharif",  "states": "Karnataka, MP, Rajasthan",           "tip": "Short duration 90–100 days. Can be grown twice a year. Good rotation with soybean."},
    "chickpea":    {"season": "Rabi",    "states": "MP, Rajasthan, Maharashtra",         "tip": "Fixes atmospheric nitrogen. Low irrigation. Short rabi crop 90–100 days."},
    "kidneybeans": {"season": "Kharif",  "states": "J&K, Himachal, Uttarakhand",         "tip": "Cool hill areas. Needs well-drained soil. Avoid waterlogging."},
    "pigeonpeas":  {"season": "Kharif",  "states": "Maharashtra, UP, Karnataka",         "tip": "Long duration (160–200 days). Drought tolerant. Good intercrop with sorghum."},
    "mothbeans":   {"season": "Kharif",  "states": "Rajasthan, Gujarat",                 "tip": "Extremely drought-tolerant. Grows in sandy soils. Important in arid zones."},
    "mungbean":    {"season": "Kharif",  "states": "Rajasthan, Maharashtra, AP",         "tip": "Short duration (60–75 days). Good intercrop with maize. Fixes nitrogen."},
    "blackgram":   {"season": "Kharif",  "states": "AP, Telangana, Maharashtra",         "tip": "60–90 day short crop. Avoid waterlogged soils. Good in rice fallows."},
    "lentil":      {"season": "Rabi",    "states": "MP, UP, Bihar",                      "tip": "Very low water requirement. Good intercrop with wheat. Improves soil fertility."},
    "pomegranate": {"season": "Annual",  "states": "Maharashtra, Karnataka, Gujarat",    "tip": "Drought tolerant. Grows in arid/semi-arid conditions. Commercial value is high."},
    "banana":      {"season": "Annual",  "states": "Tamil Nadu, Maharashtra, Gujarat",   "tip": "Heavy K feeder. Apply K-rich fertilizers every 2 months. Harvest in 9–12 months."},
    "mango":       {"season": "Summer",  "states": "UP, AP, Karnataka",                  "tip": "Takes 3–5 years to first harvest. Well-drained soils. High market value."},
    "grapes":      {"season": "Annual",  "states": "Maharashtra, Karnataka, TN",         "tip": "Requires good trellis support. Pruning is critical for quality fruit production."},
    "watermelon":  {"season": "Zaid",    "states": "UP, Karnataka, Punjab",              "tip": "Sandy loam preferred. Frequent irrigation needed. Harvest in 80–110 days."},
    "muskmelon":   {"season": "Zaid",    "states": "UP, Punjab, Haryana",               "tip": "Summer cucurbit. Needs warm dry weather at maturity. 80–100 day crop."},
    "apple":       {"season": "Annual",  "states": "J&K, Himachal, Uttarakhand",         "tip": "Cool highland crop. Requires chilling hours. Takes 4–5 years to bearing."},
    "orange":      {"season": "Annual",  "states": "Maharashtra, MP, Rajasthan",         "tip": "Semi-arid conditions. Requires well-drained soil. Nagpur oranges are famous."},
    "papaya":      {"season": "Annual",  "states": "Gujarat, AP, Maharashtra",           "tip": "Fast growing — fruit in 9–11 months. Avoid frost and waterlogging."},
    "coconut":     {"season": "Annual",  "states": "Kerala, Karnataka, Tamil Nadu",      "tip": "Coastal crop. Takes 6–10 years to first harvest. Tolerates saline conditions."},
    "cotton":      {"season": "Kharif",  "states": "Gujarat, Maharashtra, Punjab",       "tip": "Use Bt varieties for pest resistance. Requires 6–8 warm months. Regur soil ideal."},
    "jute":        {"season": "Kharif",  "states": "West Bengal, Bihar, Assam",          "tip": "Hot humid delta crop. Harvest after 4–5 months. Retting in ponds needed."},
    "coffee":      {"season": "Annual",  "states": "Karnataka, Kerala, Tamil Nadu",      "tip": "Grow under shade trees at 1000–1500m altitude. Takes 3 years to first crop."},
    "wheat":       {"season": "Rabi",    "states": "Punjab, Haryana, UP",                "tip": "Sow Oct–Nov. 4–6 irrigations at critical stages. Short-day crop."},
    "mustard":     {"season": "Rabi",    "states": "Rajasthan, UP, Haryana",             "tip": "90–110 day short crop. Low water requirement. Suitable for dryland areas."},
    "barley":      {"season": "Rabi",    "states": "Rajasthan, UP, Haryana",             "tip": "Very drought tolerant. Excellent for marginal dryland farming."},
    "sugarcane":   {"season": "Annual",  "states": "UP, Maharashtra, Karnataka",         "tip": "12–18 month crop. Ratoon cropping possible for 2–3 cycles after harvest."},
    "groundnut":   {"season": "Kharif",  "states": "Gujarat, AP, Tamil Nadu",            "tip": "Well-drained sandy loam preferred. Important oilseed crop for western India."},
    "sorghum":     {"season": "Kharif",  "states": "Maharashtra, Karnataka, MP",         "tip": "Drought-tolerant cereal. Dual-purpose grain + fodder. Grows in black soils."},
}

# ── Mode 1: Simple mode value mappings ───────────────────────────────────────
SOIL_TO_NUTRIENTS = {
    # soil_type → {N_range, P_range, K_range, ph_range}
    "sandy":    {"N": (20,  60),  "P": (20, 55),  "K": (15, 45),  "ph": (6.0, 7.5)},
    "loamy":    {"N": (60,  100), "P": (35, 70),  "K": (20, 60),  "ph": (6.0, 7.5)},
    "clay":     {"N": (70,  120), "P": (40, 80),  "K": (30, 70),  "ph": (5.5, 7.0)},
    "black":    {"N": (80,  130), "P": (30, 65),  "K": (25, 55),  "ph": (6.5, 8.5)},
    "red":      {"N": (30,  70),  "P": (20, 55),  "K": (15, 45),  "ph": (5.0, 6.5)},
    "alluvial": {"N": (60,  110), "P": (35, 75),  "K": (25, 60),  "ph": (6.5, 8.0)},
}
TEMP_LEVEL_MAP    = {"very_cold": 10, "cool": 16, "moderate": 24, "warm": 32, "very_hot": 40}
RAINFALL_LEVEL_MAP= {"very_low": 35,  "low": 55,  "medium": 100,  "high": 180, "very_high": 260}
HUMIDITY_LEVEL_MAP= {"dry": 30,       "moderate": 65,              "very_humid": 90}
SEASON_TEMP_ADJ   = {"kharif": 3, "rabi": -4, "zaid": 5, "any": 0}

# ── Mode 2: Kit mode value mappings ──────────────────────────────────────────
NPK_LEVEL_MAP = {"low": (10, 40), "medium": (50, 90), "high": (100, 135)}
PH_LEVEL_MAP  = {"acidic": (4.5, 6.0), "neutral": (6.0, 7.5), "alkaline": (7.5, 9.0)}

SEASON_HUMIDITY_MAP  = {"kharif": 75, "rabi": 55, "zaid": 60, "any": 65}
SEASON_RAINFALL_MAP  = {"kharif": 180, "rabi": 60, "zaid": 80, "any": 120}
SEASON_TEMP_MAP      = {"kharif": 28, "rabi": 18, "zaid": 32, "any": 24}


def _mid(rng):
    """Return midpoint of a (lo, hi) range."""
    return (rng[0] + rng[1]) / 2


def _predict_from_values(N, P, K, temperature, humidity, ph, rainfall):
    """Core prediction function — takes numeric values and returns full result dict."""
    X = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    X_scaled = scaler.transform(X)
    predicted_idx = model.predict(X_scaled)[0]
    predicted_crop = le.inverse_transform([predicted_idx])[0]
    proba = model.predict_proba(X_scaled)[0]
    top3_idx = np.argsort(proba)[::-1][:3]
    alternatives = [
        {"crop": le.inverse_transform([i])[0], "confidence": round(float(proba[i]) * 100, 1)}
        for i in top3_idx
    ]
    info = CROP_INFO.get(predicted_crop, {})
    return {
        "recommended_crop": predicted_crop,
        "confidence":       round(float(proba[predicted_idx]) * 100, 1),
        "season":           info.get("season", "N/A"),
        "major_states":     info.get("states", "N/A"),
        "growing_tip":      info.get("tip", ""),
        "top_3_alternatives": alternatives,
    }


def _validate_expert(data):
    errors, values = [], []
    for feat in FEATURE_NAMES:
        if feat not in data:
            errors.append(f"Missing field: {feat}")
            continue
        try:
            val = float(data[feat])
        except (ValueError, TypeError):
            errors.append(f"Invalid value for {feat}")
            continue
        lo, hi, unit = FEATURE_RANGES[feat]
        if not (lo <= val <= hi):
            errors.append(f"{feat} out of range [{lo}–{hi} {unit}], got {val}")
        values.append(val)
    return errors, values


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def health():
    return jsonify({
        "status":   "ok",
        "model":    "Random Forest Crop Recommender",
        "crops":    len(le.classes_),
        "modes":    ["simple", "kit", "expert"],
        "features": FEATURE_NAMES,
    })


@app.route("/crops", methods=["GET"])
def list_crops():
    crops = [
        {"name": c, "season": CROP_INFO.get(c, {}).get("season", "N/A"),
         "states": CROP_INFO.get(c, {}).get("states", "N/A")}
        for c in sorted(le.classes_)
    ]
    return jsonify({"total": len(crops), "crops": crops})


# ── Mode 3: Expert / numeric ──────────────────────────────────────────────────
@app.route("/predict/expert", methods=["POST"])
def predict_expert():
    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"error": "Request body must be JSON"}), 400
    errors, values = _validate_expert(data)
    if errors:
        return jsonify({"error": "Validation failed", "details": errors}), 422
    result = _predict_from_values(*values)
    result["mode"] = "expert"
    result["input"] = {f: values[i] for i, f in enumerate(FEATURE_NAMES)}
    return jsonify(result)


# ── Mode 2: Soil kit ──────────────────────────────────────────────────────────
@app.route("/predict/kit", methods=["POST"])
def predict_kit():
    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"error": "Request body must be JSON"}), 400

    allowed_npk = ["low", "medium", "high"]
    allowed_ph  = ["acidic", "neutral", "alkaline"]
    allowed_sea = ["kharif", "rabi", "zaid", "any"]

    errors = []
    for field, allowed in [("N_level", allowed_npk), ("P_level", allowed_npk),
                            ("K_level", allowed_npk), ("ph_level", allowed_ph),
                            ("season",  allowed_sea)]:
        val = data.get(field, "").lower()
        if val not in allowed:
            errors.append(f"'{field}' must be one of {allowed}, got '{val}'")
    if errors:
        return jsonify({"error": "Validation failed", "details": errors}), 422

    # Map categorical → numeric midpoints
    N  = _mid(NPK_LEVEL_MAP[data["N_level"].lower()])
    P  = _mid(NPK_LEVEL_MAP[data["P_level"].lower()])
    K  = _mid(NPK_LEVEL_MAP[data["K_level"].lower()])
    ph = _mid(PH_LEVEL_MAP[data["ph_level"].lower()])
    season = data["season"].lower()
    temp     = SEASON_TEMP_MAP[season]
    humidity = SEASON_HUMIDITY_MAP[season]
    rainfall = SEASON_RAINFALL_MAP[season]

    result = _predict_from_values(N, P, K, temp, humidity, ph, rainfall)
    result["mode"] = "kit"
    result["inferred_values"] = {"N": N, "P": P, "K": K, "ph": ph,
                                 "temperature": temp, "humidity": humidity,
                                 "rainfall": rainfall}
    result["kit_input"] = {k: data[k] for k in ["N_level","P_level","K_level","ph_level","season"]}
    return jsonify(result)


# ── Mode 1: Simple ────────────────────────────────────────────────────────────
@app.route("/predict/simple", methods=["POST"])
def predict_simple():
    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"error": "Request body must be JSON"}), 400

    allowed_soil  = list(SOIL_TO_NUTRIENTS.keys())
    allowed_temp  = list(TEMP_LEVEL_MAP.keys())
    allowed_rain  = list(RAINFALL_LEVEL_MAP.keys())
    allowed_hum   = list(HUMIDITY_LEVEL_MAP.keys())
    allowed_seas  = ["kharif", "rabi", "zaid", "any"]

    errors = []
    for field, allowed in [("soil_type",        allowed_soil),
                            ("temperature_level",allowed_temp),
                            ("rainfall_level",   allowed_rain),
                            ("humidity_level",   allowed_hum),
                            ("season",           allowed_seas)]:
        val = str(data.get(field, "")).lower()
        if val not in allowed:
            errors.append(f"'{field}' must be one of {allowed}, got '{val}'")
    if errors:
        return jsonify({"error": "Validation failed", "details": errors}), 422

    soil   = data["soil_type"].lower()
    season = data["season"].lower()
    nutrients = SOIL_TO_NUTRIENTS[soil]
    N  = _mid(nutrients["N"])
    P  = _mid(nutrients["P"])
    K  = _mid(nutrients["K"])
    ph = _mid(nutrients["ph"])
    temp     = TEMP_LEVEL_MAP[data["temperature_level"].lower()]  + SEASON_TEMP_ADJ[season]
    humidity = HUMIDITY_LEVEL_MAP[data["humidity_level"].lower()]
    rainfall = RAINFALL_LEVEL_MAP[data["rainfall_level"].lower()]

    result = _predict_from_values(N, P, K, temp, humidity, ph, rainfall)
    result["mode"] = "simple"
    result["inferred_values"] = {"N": N, "P": P, "K": K, "ph": ph,
                                 "temperature": temp, "humidity": humidity,
                                 "rainfall": rainfall}
    result["simple_input"] = {k: data[k] for k in ["soil_type","temperature_level",
                                                     "rainfall_level","humidity_level","season"]}
    return jsonify(result)


# ── Unified /predict — auto-detects mode ─────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict_unified():
    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"error": "Request body must be JSON"}), 400
    mode = data.get("mode", "").lower()
    if mode == "simple" or "soil_type" in data:
        return predict_simple()
    elif mode == "kit" or "N_level" in data:
        return predict_kit()
    else:
        return predict_expert()


if __name__ == "__main__":
    print("Starting Crop Recommendation API...")
    print(f"Model loaded: {len(le.classes_)} crops")
    print("Modes: simple | kit | expert")
    print("Running at http://localhost:5000")
    app.run(debug=True, port=5000)
