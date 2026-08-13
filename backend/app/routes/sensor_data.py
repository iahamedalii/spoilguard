import pandas as pd
from datetime import datetime
from flask import Blueprint, request, jsonify
from app import db, socketio
from app.models import SensorReading
from app.services.auth_service import require_auth
from app.services import ml_service

sensor_bp = Blueprint("sensor_data", __name__)


@sensor_bp.route("/sensor-data/<int:shipment_id>", methods=["GET"])
@require_auth
def get_sensor_data(shipment_id):
    readings = SensorReading.query.filter_by(shipment_id=shipment_id).order_by(SensorReading.timestamp.asc()).all()
    return jsonify([{
        "reading_id": r.reading_id, "timestamp": r.timestamp.isoformat(),
        "temperature_c": r.temperature_c, "humidity_pct": r.humidity_pct,
        "light_lux": r.light_lux, "co2_ppm": r.co2_ppm, "is_sensor_fault": r.is_sensor_fault,
    } for r in readings])


@sensor_bp.route("/sensor-data", methods=["POST"])
@require_auth
def post_sensor_data():
    data = request.get_json(force=True)
    shipment_id = data["shipment_id"]

    recent = SensorReading.query.filter_by(shipment_id=shipment_id).order_by(SensorReading.timestamp.asc()).all()
    recent_df = pd.DataFrame([{
        "temperature_c": r.temperature_c, "humidity_pct": r.humidity_pct,
        "light_lux": r.light_lux, "co2_ppm": r.co2_ppm, "timestamp": r.timestamp,
    } for r in recent])

    latest_row = {
        "temperature_c": data["temperature_c"], "humidity_pct": data["humidity_pct"],
        "light_lux": data["light_lux"], "co2_ppm": data["co2_ppm"],
        "humidity_change_rate": (data["humidity_pct"] - recent[-1].humidity_pct) / (10 / 60) if recent else 0,
    }

    is_fault = ml_service.check_sensor_fault(latest_row, recent_df)

    reading = SensorReading(
        shipment_id=shipment_id, sensor_id=data.get("sensor_id", f"SENSOR_{shipment_id}"),
        timestamp=datetime.utcnow(),
        temperature_c=data["temperature_c"], humidity_pct=data["humidity_pct"],
        light_lux=data["light_lux"], co2_ppm=data["co2_ppm"], is_sensor_fault=is_fault,
    )
    db.session.add(reading)
    db.session.commit()

    payload = {
        "shipment_id": shipment_id, "reading_id": reading.reading_id,
        "temperature_c": reading.temperature_c, "humidity_pct": reading.humidity_pct,
        "light_lux": reading.light_lux, "co2_ppm": reading.co2_ppm,
        "is_sensor_fault": is_fault, "timestamp": reading.timestamp.isoformat(),
    }
    socketio.emit("sensor_reading", payload)

    return jsonify(payload), 201
