"""Flask entrypoint for the Airbnb Price Prediction Web Application."""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

from app.predictor import PRESET_LISTINGS, AirbnbPricePredictor

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(APP_DIR / "templates"),
        static_folder=str(APP_DIR / "static"),
    )
    app.config["TEMPLATES_AUTO_RELOAD"] = True
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
    predictor = AirbnbPricePredictor(ARTIFACTS_DIR)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "models": ["MLP (FNN)", "TabNet"]})

    @app.get("/api/metadata")
    def metadata():
        return jsonify({
            "feature_metadata": predictor.feature_metadata,
            "metrics_comparison": predictor.metrics_comparison,
            "mlp_config": predictor.mlp_config,
            "presets": PRESET_LISTINGS,
        })

    @app.post("/api/predict")
    def predict():
        payload = request.get_json(silent=True) or {}
        try:
            result = predictor.predict_and_explain(payload)
            return jsonify(result)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.get("/plots/<path:filename>")
    def serve_plot(filename: str):
        return send_from_directory(str(PLOTS_DIR), filename)

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
