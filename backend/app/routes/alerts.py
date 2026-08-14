from flask import Blueprint, jsonify, request
from app.models import Alert
from app.services.auth_service import require_auth

alerts_bp = Blueprint("alerts", __name__)


@alerts_bp.route("/alerts", methods=["GET"])
@require_auth
def list_alerts():
    page = request.args.get("page", 1, type=int)
    per_page = min(request.args.get("per_page", 20, type=int), 100)
    pagination = Alert.query.order_by(Alert.timestamp.desc()).paginate(page=page, per_page=per_page, error_out=False)
    return jsonify({
        "items": [{
            "alert_id": a.alert_id, "shipment_id": a.shipment_id, "alert_type": a.alert_type,
            "risk_level": a.risk_level, "uncertainty_level": a.uncertainty_level,
            "action_taken": a.action_taken, "timestamp": a.timestamp.isoformat() if a.timestamp else None,
        } for a in pagination.items],
        "page": pagination.page, "per_page": pagination.per_page,
        "total": pagination.total, "total_pages": pagination.pages,
    })
