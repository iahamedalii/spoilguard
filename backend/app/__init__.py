import os
from flask import Flask
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from flask_socketio import SocketIO

db = SQLAlchemy()
socketio = SocketIO(cors_allowed_origins="*")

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

    # Blueprints are registered in Milestone 9 (Backend API). Milestone 3
    # scope is the schema/models/migrations only.

    return app
