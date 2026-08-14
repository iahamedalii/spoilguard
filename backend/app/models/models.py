from datetime import datetime
from app import db


class Shipment(db.Model):
    __tablename__ = "shipments"

    shipment_id = db.Column(db.Integer, primary_key=True)
    cargo_type = db.Column(db.String(50), nullable=False)
    source_location = db.Column(db.String(100))
    destination_location = db.Column(db.String(100))
    status = db.Column(db.String(20), default="in_transit")
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    readings = db.relationship("SensorReading", backref="shipment", lazy="dynamic")
    predictions = db.relationship("Prediction", backref="shipment", lazy="dynamic")
    routes = db.relationship("Route", backref="shipment", lazy="dynamic")
    alerts = db.relationship("Alert", backref="shipment", lazy="dynamic")
    events = db.relationship("ShipmentEvent", backref="shipment", lazy="dynamic")


class SensorReading(db.Model):
    __tablename__ = "sensor_readings"

    reading_id = db.Column(db.Integer, primary_key=True)
    shipment_id = db.Column(db.Integer, db.ForeignKey("shipments.shipment_id"), index=True)
    sensor_id = db.Column(db.String(20))
    timestamp = db.Column(db.DateTime, nullable=False, index=True)
    temperature_c = db.Column(db.Float)
    humidity_pct = db.Column(db.Float)
    light_lux = db.Column(db.Float)
    co2_ppm = db.Column(db.Float)
    is_sensor_fault = db.Column(db.Boolean, default=False)


class Prediction(db.Model):
    __tablename__ = "predictions"

    prediction_id = db.Column(db.Integer, primary_key=True)
    shipment_id = db.Column(db.Integer, db.ForeignKey("shipments.shipment_id"), index=True)
    spoilage_risk = db.Column(db.Float)
    uncertainty = db.Column(db.Float)
    confidence_level = db.Column(db.String(10))
    explanation = db.Column(db.Text)
    model_version = db.Column(db.String(50))
    prediction_timestamp = db.Column(db.DateTime, default=datetime.utcnow, index=True)


class Warehouse(db.Model):
    __tablename__ = "warehouses"

    warehouse_id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100))
    latitude = db.Column(db.Float)
    longitude = db.Column(db.Float)
    storage_capacity = db.Column(db.Integer)
    is_available = db.Column(db.Boolean, default=True)


class Route(db.Model):
    __tablename__ = "routes"

    route_id = db.Column(db.Integer, primary_key=True)
    shipment_id = db.Column(db.Integer, db.ForeignKey("shipments.shipment_id"), index=True)
    original_destination = db.Column(db.String(100))
    recommended_destination = db.Column(db.String(100))
    path = db.Column(db.Text)  # JSON-encoded list of node names
    distance_km = db.Column(db.Float)
    estimated_arrival_minutes = db.Column(db.Integer)
    original_eta_minutes = db.Column(db.Integer)
    risk_reduction_pct = db.Column(db.Float)
    status = db.Column(db.String(20), default="proposed")
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)


class Alert(db.Model):
    __tablename__ = "alerts"

    alert_id = db.Column(db.Integer, primary_key=True)
    shipment_id = db.Column(db.Integer, db.ForeignKey("shipments.shipment_id"), index=True)
    alert_type = db.Column(db.String(20))
    risk_level = db.Column(db.String(10))
    uncertainty_level = db.Column(db.String(10))
    action_taken = db.Column(db.String(20))
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, index=True)


class ShipmentEvent(db.Model):
    __tablename__ = "shipment_events"

    event_id = db.Column(db.Integer, primary_key=True)
    shipment_id = db.Column(db.Integer, db.ForeignKey("shipments.shipment_id"), index=True)
    event_type = db.Column(db.String(30))
    description = db.Column(db.Text)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, index=True)


class User(db.Model):
    __tablename__ = "users"

    user_id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True)
    password_hash = db.Column(db.String(255))
    role = db.Column(db.String(20), default="viewer")
