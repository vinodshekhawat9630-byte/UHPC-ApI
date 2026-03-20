# model_api.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import os

app = Flask(__name__)
CORS(app)

model   = joblib.load("UHPC_XGB_Model.pkl")
columns = joblib.load("model_columns.pkl")
print(f"Model loaded — {len(columns)} features")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        row  = request.json
        df   = pd.DataFrame([row], columns=columns).fillna(0)
        pred = float(model.predict(df)[0])
        return jsonify({"strength": round(pred, 2)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "features": len(columns)})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
