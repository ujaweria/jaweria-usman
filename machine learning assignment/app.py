from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

from password_features import extract_features

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "password_model.joblib"

if not MODEL_PATH.exists():
    raise SystemExit(
        f"Model file not found: {MODEL_PATH}\nRun: python train_model.py"
    )

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
classes = [int(value) for value in bundle["classes"]]
class_names = {int(key): value for key, value in bundle["class_names"].items()}
feature_names = bundle["feature_names"]

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("password"), str):
        return jsonify({"error": "Request body must contain a 'password' string."}), 400

    password = data["password"]
    if len(password) > 256:
        return jsonify({"error": "Password must be at most 256 characters."}), 400

    features = np.asarray([extract_features(password)], dtype=np.float32)
    probabilities = model.predict_proba(features)[0]
    index = int(np.argmax(probabilities))
    label = classes[index]

    return jsonify(
        {
            "password_length": len(password),
            "label": label,
            "strength": class_names.get(label, str(label)),
            "confidence": round(float(probabilities[index]), 4),
            "scores": {
                class_names.get(int(c), str(c)): round(float(p), 4)
                for c, p in zip(model.classes_, probabilities)
            },
            "features": feature_names,
        }
    )


if __name__ == "__main__":
    print("Open http://localhost:5000 in your browser", flush=True)
    app.run(host="127.0.0.1", port=5000, debug=False)
