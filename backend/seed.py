"""Seed the database: one admin user, and the warehouses table from
Milestone 8's transport-graph seed data."""
import json
from pathlib import Path
from app import create_app, db
from app.models import User, Warehouse
from app.services.auth_service import hash_password

BASE = Path(__file__).resolve().parent.parent
WAREHOUSES_JSON = BASE / "data" / "processed" / "warehouses_seed.json"


def main():
    app = create_app()
    with app.app_context():
        if not User.query.filter_by(username="admin").first():
            admin = User(username="admin", password_hash=hash_password("admin123"), role="admin")
            db.session.add(admin)
            print("Created admin user (username=admin, password=admin123)")
        else:
            print("Admin user already exists")

        if Warehouse.query.count() == 0:
            warehouses = json.loads(WAREHOUSES_JSON.read_text())
            for w in warehouses:
                db.session.add(Warehouse(
                    warehouse_id=w["warehouse_id"], name=w["name"],
                    latitude=w["latitude"], longitude=w["longitude"],
                    storage_capacity=w["storage_capacity"], is_available=w["is_available"],
                ))
            print(f"Seeded {len(warehouses)} warehouses")
        else:
            print("Warehouses already seeded")

        db.session.commit()

if __name__ == "__main__":
    main()
