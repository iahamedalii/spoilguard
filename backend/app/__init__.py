import os
from dotenv import load_dotenv
load_dotenv()
from flask import Flask
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from flask_socketio import SocketIO

db = SQLAlchemy()
socketio = SocketIO(cors_allowed_origins="*", async_mode="threading")

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql+psycopg2://coldchain_app:coldchain_dev_pw@localhost:5432/coldchain_db",
)


def create_app():
    app = Flask(__name__)
    app.config["SQLALCHEMY_DATABASE_URI"] = DATABASE_URL
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    app.config["JWT_SECRET"] = os.environ.get("JWT_SECRET", "dev-secret-change-in-prod")

    CORS(app)
    db.init_app(app)
    socketio.init_app(app)

    from app.services.logging_service import configure_logging
    configure_logging(app)

    from app.routes.auth import auth_bp
    from app.routes.shipments import shipments_bp
    from app.routes.sensor_data import sensor_bp
    from app.routes.predictions import predictions_bp
    from app.routes.warehouses import warehouses_bp
    from app.routes.routing import routing_bp
    from app.routes.alerts import alerts_bp
    from app.routes.model_metrics import metrics_bp

    app.register_blueprint(auth_bp, url_prefix="/api/auth")
    app.register_blueprint(shipments_bp, url_prefix="/api")
    app.register_blueprint(sensor_bp, url_prefix="/api")
    app.register_blueprint(predictions_bp, url_prefix="/api")
    app.register_blueprint(warehouses_bp, url_prefix="/api")
    app.register_blueprint(routing_bp, url_prefix="/api")
    app.register_blueprint(alerts_bp, url_prefix="/api")
    app.register_blueprint(metrics_bp, url_prefix="/api")

    import yaml
    from pathlib import Path
    from flask_swagger_ui import get_swaggerui_blueprint

    @app.route("/api/openapi.json")
    def openapi_spec():
        spec_path = Path(__file__).resolve().parent.parent / "openapi.yaml"
        with open(spec_path) as f:
            spec = yaml.safe_load(f)
        return spec

    swaggerui_bp = get_swaggerui_blueprint("/api/docs", "/api/openapi.json", config={"app_name": "ColdChain Digital Twin API"})
    app.register_blueprint(swaggerui_bp, url_prefix="/api/docs")

    @app.route("/api/health", methods=["GET"])
    def health():
        return {"status": "ok"}

    return app
