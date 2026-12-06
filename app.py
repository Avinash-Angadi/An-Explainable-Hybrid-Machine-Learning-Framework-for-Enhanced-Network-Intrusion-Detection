#!/usr/bin/env python3
"""
Flask Backend for Hybrid IDS Dashboard
"""

import os
import traceback
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from hybrid_ids import predict_on_csv
from datetime import datetime
import json

app = Flask(__name__, static_folder=None, template_folder=None)
CORS(app)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("static", exist_ok=True)


@app.route("/")
def index():
    """Serve main dashboard"""
    return send_from_directory(".", "index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Main prediction endpoint
    """
    try:
        csv_file = request.files.get("file")
        if not csv_file:
            return jsonify({"error": "No file uploaded"}), 400

        # Get threshold from form
        threshold = float(request.form.get("threshold", 0.10))

        # Save uploaded file
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        save_path = os.path.join(UPLOAD_DIR, f"test_{timestamp}.csv")
        csv_file.save(save_path)

        print(f"\n📁 File uploaded: {save_path}")
        print(f"🎯 Threshold: {threshold*100}%")
        
        # Run prediction
        result = predict_on_csv(save_path, attack_ratio_threshold=threshold)

        return jsonify({
            "message": "Analysis complete",
            "result": result,
            "timestamp": datetime.now().isoformat()
        })

    except FileNotFoundError as e:
        error_msg = "Model files not found. Please train the model first."
        print(f"❌ {error_msg}")
        return jsonify({"error": error_msg}), 404
    
    except Exception as e:
        error_msg = str(e)
        print(f"❌ Error: {error_msg}")
        traceback.print_exc()
        return jsonify({"error": error_msg}), 500


@app.route("/api/health", methods=["GET"])
def health_check():
    """
    Health check endpoint
    """
    models_exist = all([
        os.path.exists(f"models/{f}") 
        for f in ["rf_model.pkl", "gb_model.pkl", "lstm_model.h5", 
                  "meta_clf.pkl", "scaler.pkl", "label_encoder.pkl"]
    ])
    
    return jsonify({
        "status": "healthy" if models_exist else "models_missing",
        "models_trained": models_exist,
        "timestamp": datetime.now().isoformat()
    })


@app.route("/models/<path:filename>")
def serve_model_files(filename):
    """
    Serve model artifacts (SHAP plots, etc.)
    """
    return send_from_directory("models", filename)


@app.route("/static/<path:filename>")
def serve_static(filename):
    """
    Serve static files
    """
    return send_from_directory(".", filename)


@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Resource not found"}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "Internal server error"}), 500


if __name__ == "__main__":
    print("\n" + "="*70)
    print("🛡️  HYBRID IDS DASHBOARD - STARTING")
    print("="*70)
    print("\n📍 Dashboard URL: http://localhost:5002")
    print("📍 API Health:    http://localhost:5002/api/health")
    print("\n🔧 Press Ctrl+C to stop the server")
    print("\n" + "="*70 + "\n")
    
    app.run(host="0.0.0.0", port=5002, debug=True)