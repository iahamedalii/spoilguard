import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Must be set BEFORE `app` is first imported, since app/__init__.py reads
# DATABASE_URL as a module-level constant at import time.
os.environ["DATABASE_URL"] = "sqlite:///:memory:"

import pytest
from app import create_app, db
from app.models import User
from app.services.auth_service import hash_password


@pytest.fixture
def app():
    application = create_app()
    application.config["TESTING"] = True

    with application.app_context():
        db.create_all()
        db.session.add(User(username="testadmin", password_hash=hash_password("testpass"), role="admin"))
        db.session.commit()

    yield application

    with application.app_context():
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def auth_headers(client):
    resp = client.post("/api/auth/login", json={"username": "testadmin", "password": "testpass"})
    token = resp.get_json()["token"]
    return {"Authorization": f"Bearer {token}"}
