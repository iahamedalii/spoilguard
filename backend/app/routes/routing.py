from flask import Blueprint, jsonify
from app.models import Route
from app.services.auth_service import require_auth

routing_bp = Blueprint("routing", __name__)


@routing_bp.route("/routes/<int:shipment_id>", methods=["GET"])
@require_auth
def get_routes(shipment_id):
    routes = Route.query.filter_by(shipment_id=shipment_id).order_by(Route.created_at.desc()).all()
    return jsonify([{
        "route_id": r.route_id, "original_destination": r.original_destination,
        "recommended_destination": r.recommended_destination, "path": r.path,
        "distance_km": r.distance_km, "estimated_arrival_minutes": r.estimated_arrival_minutes,
        "original_eta_minutes": r.original_eta_minutes, "risk_reduction_pct": r.risk_reduction_pct,
        "status": r.status,
    } for r in routes])
