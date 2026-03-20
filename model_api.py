# model_api.py
# Place this file in the same folder as UHPC_XGB_Model.pkl and model_columns.pkl
# Run with: python model_api.py

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import os

app = Flask(__name__)
CORS(app)  # Allows the React app at localhost:5173 to call this API

# Load model and column order
MODEL_PATH   = "UHPC_XGB_Model.pkl"
COLUMNS_PATH = "model_columns.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
if not os.path.exists(COLUMNS_PATH):
    raise FileNotFoundError(f"Columns file not found: {COLUMNS_PATH}")

model   = joblib.load(MODEL_PATH)
columns = joblib.load(COLUMNS_PATH)
print(f"Model loaded — {len(columns)} features")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        row = request.json                          # dict sent from React
        df  = pd.DataFrame([row], columns=columns).fillna(0)
        pred = float(model.predict(df)[0])
        return jsonify({"strength": round(pred, 2)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "features": len(columns)})

if __name__ == "__main__":
    print("Starting UHPC prediction API on http://localhost:5000")
    if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
