import json
from pathlib import Path
from flask import Blueprint, jsonify
from app.services.auth_service import require_auth

metrics_bp = Blueprint("model_metrics", __name__)
DOCS_DIR = Path(__file__).resolve().parents[3] / "docs"


@metrics_bp.route("/model-metrics", methods=["GET"])
@require_auth
def model_metrics():
    baseline = json.loads((DOCS_DIR / "baseline_comparison.json").read_text())
    mc_dropout = json.loads((DOCS_DIR / "mc_dropout_results.json").read_text())
    anomaly = json.loads((DOCS_DIR / "anomaly_detection_results.json").read_text())
    return jsonify({
        "model_comparison": baseline,
        "mc_dropout_calibration": {
            "ece": mc_dropout["calibration"]["ece"],
            "chosen_n_passes": mc_dropout["chosen_operating_n"],
            "pass_count_ablation": mc_dropout["pass_count_ablation"],
        },
        "anomaly_detection": {
            "precision": anomaly["precision"], "recall": anomaly["recall"], "f1": anomaly["f1"],
        },
    })
