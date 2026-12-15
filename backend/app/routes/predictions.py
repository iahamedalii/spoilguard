import pandas as pd
from datetime import datetime
from flask import Blueprint, request, jsonify
from app import db, socketio
from app.models import SensorReading, Prediction, Shipment, Alert, ShipmentEvent, Route
from app.services.auth_service import require_auth
from app.services import ml_service

predictions_bp = Blueprint("predictions", __name__)


@predictions_bp.route("/predict", methods=["POST"])
@require_auth
def predict():
    data = request.get_json(force=True)
    shipment_id = data["shipment_id"]

    shipment = Shipment.query.get(shipment_id)
    if not shipment:
        return jsonify({"error": "shipment not found"}), 404

    readings = SensorReading.query.filter_by(shipment_id=shipment_id).order_by(SensorReading.timestamp.asc()).all()
    if not readings:
        return jsonify({"error": "no sensor readings for this shipment"}), 400

    latest = readings[-1]
    if latest.is_sensor_fault:
        # Per system design: skip prediction entirely when the latest
        # reading was flagged as a sensor fault
        decision = ml_service.make_decision(0.0, 0.0, is_sensor_fault=True)
        alert = Alert(
            shipment_id=shipment_id, alert_type="SENSOR", risk_level=decision.risk_level,
            uncertainty_level=decision.uncertainty_level, action_taken=decision.action,
        )
        db.session.add(alert)
        event = ShipmentEvent(shipment_id=shipment_id, event_type="SENSOR_FAULT", description=decision.event_description)
        db.session.add(event)
        db.session.commit()
        payload = {
            "shipment_id": shipment_id, "action": decision.action,
            "event_description": decision.event_description, "alert_id": alert.alert_id,
        }
        socketio.emit("prediction_skipped", payload)
        return jsonify(payload), 200

    readings_df = pd.DataFrame([{
        "temperature_c": r.temperature_c, "humidity_pct": r.humidity_pct,
        "light_lux": r.light_lux, "co2_ppm": r.co2_ppm, "timestamp": r.timestamp,
        "fruit_type": shipment.cargo_type,
        "delivery_delay_hours": 0.0, "distance_remaining_km": 500.0,
    } for r in readings])
    engineered = ml_service.engineer_features(readings_df)

    prior_preds = (
        Prediction.query.filter_by(shipment_id=shipment_id)
        .order_by(Prediction.prediction_timestamp.asc(), Prediction.prediction_id.asc())
        .all()
    )
    prior_history = [(p.spoilage_risk, p.uncertainty, False) for p in prior_preds]

    spoilage_risk, uncertainty, confidence_level = ml_service.predict_risk(engineered)

    prediction = Prediction(
        shipment_id=shipment_id, spoilage_risk=spoilage_risk, uncertainty=uncertainty,
        confidence_level=confidence_level, explanation=f"MC Dropout (N=30 passes); std across passes = {uncertainty:.4f}.",
        model_version="lstm_mc_dropout_v1",
    )
    db.session.add(prediction)
    db.session.flush()

    decision = ml_service.make_decision(
        spoilage_risk, uncertainty, is_sensor_fault=False, prior_history=prior_history
    )
    alert = Alert(
        shipment_id=shipment_id, alert_type="PREDICTION", risk_level=decision.risk_level,
        uncertainty_level=decision.uncertainty_level, action_taken=decision.action,
    )
    db.session.add(alert)
    event = ShipmentEvent(shipment_id=shipment_id, event_type=decision.action, description=decision.event_description)
    db.session.add(event)

    route_payload = None
    if decision.action == "REROUTE":
        reroute = ml_service.get_reroute(shipment.source_location, shipment.destination_location)
        if reroute:
            route = Route(
                shipment_id=shipment_id, original_destination=shipment.destination_location,
                recommended_destination=reroute["recommended_warehouse"],
                path=",".join(reroute["path"]), distance_km=reroute["distance_km"],
                estimated_arrival_minutes=reroute["estimated_arrival_minutes"],
                original_eta_minutes=reroute["original_eta_minutes"],
                risk_reduction_pct=reroute["risk_reduction_pct"], status="proposed",
            )
            db.session.add(route)
            db.session.flush()
            route_payload = {
                "route_id": route.route_id, "recommended_destination": route.recommended_destination,
                "distance_km": route.distance_km, "estimated_arrival_minutes": route.estimated_arrival_minutes,
                "original_eta_minutes": route.original_eta_minutes, "risk_reduction_pct": route.risk_reduction_pct,
            }
        else:
            # no eligible warehouse -> fall back rather than fabricate a route
            decision.action = "WARN"
            alert.action_taken = "WARN"

    db.session.commit()

    payload = {
        "shipment_id": shipment_id, "spoilage_risk": round(spoilage_risk, 4),
        "uncertainty": round(uncertainty, 4), "confidence_level": confidence_level,
        "explanation": prediction.explanation, "model_version": "lstm_mc_dropout_v1",
        "prediction_timestamp": prediction.prediction_timestamp.isoformat() if prediction.prediction_timestamp else datetime.utcnow().isoformat(),
        "risk_level": decision.risk_level, "uncertainty_level": decision.uncertainty_level,
        "action": decision.action, "event_description": decision.event_description,
        "alert_id": alert.alert_id, "route": route_payload,
    }
    socketio.emit("prediction", payload)
    return jsonify(payload), 200


@predictions_bp.route("/predictions/<int:shipment_id>", methods=["GET"])
@require_auth
def get_predictions(shipment_id):
    preds = Prediction.query.filter_by(shipment_id=shipment_id).order_by(Prediction.prediction_timestamp.desc()).all()
    return jsonify([{
        "prediction_id": p.prediction_id, "spoilage_risk": p.spoilage_risk, "uncertainty": p.uncertainty,
        "confidence_level": p.confidence_level, "explanation": p.explanation,
        "prediction_timestamp": p.prediction_timestamp.isoformat() if p.prediction_timestamp else None,
    } for p in preds])


@predictions_bp.route("/decisions/<int:shipment_id>", methods=["GET"])
@require_auth
def get_decisions(shipment_id):
    alerts = Alert.query.filter_by(shipment_id=shipment_id).order_by(Alert.timestamp.desc()).all()
    return jsonify([{
        "alert_id": a.alert_id, "risk_level": a.risk_level, "uncertainty_level": a.uncertainty_level,
        "action_taken": a.action_taken, "timestamp": a.timestamp.isoformat() if a.timestamp else None,
    } for a in alerts])
