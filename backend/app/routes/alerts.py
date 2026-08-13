from flask import Blueprint, jsonify
from app.models import Alert
from app.services.auth_service import require_auth

alerts_bp = Blueprint("alerts", __name__)


@alerts_bp.route("/alerts", methods=["GET"])
@require_auth
def list_alerts():
    alerts = Alert.query.order_by(Alert.timestamp.desc()).limit(100).all()
    return jsonify([{
        "alert_id": a.alert_id, "shipment_id": a.shipment_id, "alert_type": a.alert_type,
        "risk_level": a.risk_level, "uncertainty_level": a.uncertainty_level,
        "action_taken": a.action_taken, "timestamp": a.timestamp.isoformat() if a.timestamp else None,
    } for a in alerts])
