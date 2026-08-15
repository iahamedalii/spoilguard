from flask import Blueprint, jsonify, request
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
    
import json
from pathlib import Path

@routing_bp.route("/graph/nodes", methods=["GET"])
@require_auth
def get_graph_nodes():
    graph_path = Path(__file__).resolve().parents[3] / "data" / "processed" / "transport_graph.json"
    with open(graph_path) as f:
        graph_data = json.load(f)
    return jsonify(graph_data["nodes"])


from app.services.routing import load_graph, compute_route as compute_route_algo
@routing_bp.route("/routing/path", methods=["GET"])
@require_auth
def get_path():
    source = request.args.get("source")
    destination = request.args.get("destination")
    if not source or not destination:
        return jsonify({"error": "source and destination query params required"}), 400
    graph = load_graph()
    if source not in graph.nodes or destination not in graph.nodes:
        return jsonify({"error": "unknown node"}), 400
    result = compute_route_algo(graph, source, destination, algorithm="astar")
    return jsonify({
        "path": result.path,
        "distance_km": result.distance_km,
        "estimated_arrival_minutes": result.estimated_arrival_minutes,
    })