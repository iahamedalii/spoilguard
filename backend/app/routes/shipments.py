from flask import Blueprint, request, jsonify
from datetime import datetime, timedelta
import random
from app import db, socketio
from app.models import Shipment, SensorReading, ShipmentEvent
from app.services.auth_service import require_auth

shipments_bp = Blueprint("shipments", __name__)

FRUITS = ["Orange", "Pineapple", "Banana", "Tomato"]
BASELINES = {
    "Orange": (23, 90, 12, 360), "Pineapple": (24, 88, 15, 370),
    "Banana": (22, 85, 10, 350), "Tomato": (23, 87, 14, 365),
}


@shipments_bp.route("/shipments", methods=["GET"])
@require_auth
def list_shipments():
    page = request.args.get("page", 1, type=int)
    per_page = min(request.args.get("per_page", 20, type=int), 100)
    pagination = Shipment.query.order_by(Shipment.created_at.desc()).paginate(page=page, per_page=per_page, error_out=False)
    return jsonify({
        "items": [{
            "shipment_id": s.shipment_id, "cargo_type": s.cargo_type,
            "source_location": s.source_location, "destination_location": s.destination_location,
            "status": s.status, "created_at": s.created_at.isoformat() if s.created_at else None,
        } for s in pagination.items],
        "page": pagination.page, "per_page": pagination.per_page,
        "total": pagination.total, "total_pages": pagination.pages,
    })


@shipments_bp.route("/shipments", methods=["POST"])
@require_auth
def create_shipment():
    data = request.get_json(force=True)
    cargo_type = data.get("cargo_type", random.choice(FRUITS))
    shipment = Shipment(
        cargo_type=cargo_type,
        source_location=data.get("source_location", "Hub_0"),
        destination_location=data.get("destination_location", "Hub_1"),
        status="in_transit",
    )
    db.session.add(shipment)
    db.session.flush()

    # auto-seed a baseline reading so the shipment has data immediately
    base = BASELINES.get(cargo_type, BASELINES["Orange"])
    reading = SensorReading(
        shipment_id=shipment.shipment_id, sensor_id=f"SENSOR_{shipment.shipment_id}",
        timestamp=datetime.utcnow(),
        temperature_c=base[0], humidity_pct=base[1], light_lux=base[2], co2_ppm=base[3],
        is_sensor_fault=False,
    )
    db.session.add(reading)

    event = ShipmentEvent(
        shipment_id=shipment.shipment_id, event_type="CREATED",
        description=f"Shipment created: {cargo_type} from {shipment.source_location} to {shipment.destination_location}",
    )
    db.session.add(event)
    db.session.commit()

    socketio.emit("shipment_created", {"shipment_id": shipment.shipment_id, "cargo_type": cargo_type})

    return jsonify({"shipment_id": shipment.shipment_id, "cargo_type": cargo_type, "status": "in_transit"}), 201


@shipments_bp.route("/shipments/<int:shipment_id>/events", methods=["GET"])
@require_auth
def get_events(shipment_id):
    events = ShipmentEvent.query.filter_by(shipment_id=shipment_id).order_by(ShipmentEvent.timestamp.desc()).all()
    return jsonify([{
        "event_id": e.event_id, "event_type": e.event_type,
        "description": e.description, "timestamp": e.timestamp.isoformat() if e.timestamp else None,
    } for e in events])
