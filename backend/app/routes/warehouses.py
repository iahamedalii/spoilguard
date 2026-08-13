from flask import Blueprint, jsonify
from app.services.auth_service import require_auth
from app.services import ml_service

warehouses_bp = Blueprint("warehouses", __name__)


@warehouses_bp.route("/warehouses", methods=["GET"])
@require_auth
def list_warehouses():
    return jsonify(ml_service.get_warehouses())
