from flask import Blueprint, request, jsonify
from app import db
from app.models import User
from app.services.auth_service import check_password, issue_token

auth_bp = Blueprint("auth", __name__)


@auth_bp.route("/login", methods=["POST"])
def login():
    data = request.get_json(force=True)
    username = data.get("username")
    password = data.get("password")
    if not username or not password:
        return jsonify({"error": "username and password required"}), 400

    user = User.query.filter_by(username=username).first()
    if not user or not check_password(password, user.password_hash):
        return jsonify({"error": "invalid credentials"}), 401

    token = issue_token(user.user_id, user.username, user.role)
    return jsonify({"token": token, "user": {"username": user.username, "role": user.role}})
