"""API integration tests (Milestone 9), against an isolated in-memory
SQLite test database -- never touches the real dev Postgres data."""


class TestAuth:
    def test_login_success(self, client):
        resp = client.post("/api/auth/login", json={"username": "testadmin", "password": "testpass"})
        assert resp.status_code == 200
        assert "token" in resp.get_json()

    def test_login_wrong_password(self, client):
        resp = client.post("/api/auth/login", json={"username": "testadmin", "password": "wrong"})
        assert resp.status_code == 401

    def test_login_missing_fields(self, client):
        resp = client.post("/api/auth/login", json={"username": "testadmin"})
        assert resp.status_code == 400


class TestAuthRequired:
    def test_shipments_requires_auth(self, client):
        resp = client.get("/api/shipments")
        assert resp.status_code == 401

    def test_shipments_rejects_bad_token(self, client):
        resp = client.get("/api/shipments", headers={"Authorization": "Bearer garbage"})
        assert resp.status_code == 401


class TestShipments:
    def test_create_and_list_shipment(self, client, auth_headers):
        resp = client.post("/api/shipments", headers=auth_headers, json={
            "cargo_type": "Orange", "source_location": "Hub_0", "destination_location": "Hub_1",
        })
        assert resp.status_code == 201
        shipment_id = resp.get_json()["shipment_id"]

        list_resp = client.get("/api/shipments", headers=auth_headers)
        assert list_resp.status_code == 200
        body = list_resp.get_json()
        assert "items" in body and "total" in body
        ids = [s["shipment_id"] for s in body["items"]]
        assert shipment_id in ids

    def test_shipment_auto_seeds_a_reading(self, client, auth_headers):
        resp = client.post("/api/shipments", headers=auth_headers, json={"cargo_type": "Banana"})
        shipment_id = resp.get_json()["shipment_id"]
        readings = client.get(f"/api/sensor-data/{shipment_id}", headers=auth_headers).get_json()
        assert len(readings) >= 1

    def test_shipment_events_recorded(self, client, auth_headers):
        resp = client.post("/api/shipments", headers=auth_headers, json={"cargo_type": "Tomato"})
        shipment_id = resp.get_json()["shipment_id"]
        events = client.get(f"/api/shipments/{shipment_id}/events", headers=auth_headers).get_json()
        assert any(e["event_type"] == "CREATED" for e in events)


class TestSensorData:
    def test_post_normal_reading_not_flagged(self, client, auth_headers):
        s = client.post("/api/shipments", headers=auth_headers, json={"cargo_type": "Orange"}).get_json()
        resp = client.post("/api/sensor-data", headers=auth_headers, json={
            "shipment_id": s["shipment_id"], "temperature_c": 23, "humidity_pct": 90, "light_lux": 12, "co2_ppm": 360,
        })
        assert resp.status_code == 201
        assert resp.get_json()["is_sensor_fault"] is False

    def test_post_implausible_reading_flagged(self, client, auth_headers):
        s = client.post("/api/shipments", headers=auth_headers, json={"cargo_type": "Orange"}).get_json()
        resp = client.post("/api/sensor-data", headers=auth_headers, json={
            "shipment_id": s["shipment_id"], "temperature_c": 99, "humidity_pct": 90, "light_lux": 12, "co2_ppm": 360,
        })
        assert resp.status_code == 201
        assert resp.get_json()["is_sensor_fault"] is True


class TestAlerts:
    def test_alerts_list_returns_200(self, client, auth_headers):
        resp = client.get("/api/alerts", headers=auth_headers)
        assert resp.status_code == 200
        body = resp.get_json()
        assert "items" in body
        assert isinstance(body["items"], list)


class TestWarehouses:
    def test_warehouses_list_returns_seeded_data(self, client, auth_headers):
        resp = client.get("/api/warehouses", headers=auth_headers)
        assert resp.status_code == 200
        assert len(resp.get_json()) > 0


class TestModelMetrics:
    def test_model_metrics_returns_real_report_data(self, client, auth_headers):
        resp = client.get("/api/model-metrics", headers=auth_headers)
        assert resp.status_code == 200
        data = resp.get_json()
        assert "model_comparison" in data
        assert "lstm" in data["model_comparison"]


class TestPredictHysteresis:
    def test_predict_endpoint_applies_m2_k2_hysteresis(self, client, auth_headers, monkeypatch):
        from app.services import ml_service

        s = client.post("/api/shipments", headers=auth_headers, json={
            "cargo_type": "Orange", "source_location": "Hub_0", "destination_location": "Hub_5",
        }).get_json()
        client.post("/api/sensor-data", headers=auth_headers, json={
            "shipment_id": s["shipment_id"], "temperature_c": 30.0, "humidity_pct": 95.0, "light_lux": 20.0, "co2_ppm": 400.0,
        })

        seq = iter([
            (0.95, 0.0005, "HIGH"),
            (0.96, 0.0004, "HIGH"),
            (0.92, 0.0500, "LOW"),
            (0.30, 0.0004, "HIGH"),
            (0.25, 0.0004, "HIGH"),
        ])
        monkeypatch.setattr(ml_service, "predict_risk", lambda _df: next(seq))

        actions = [
            client.post("/api/predict", headers=auth_headers, json={"shipment_id": s["shipment_id"]}).get_json()["action"]
            for _ in range(5)
        ]
        assert actions == ["WARN", "REROUTE", "REROUTE", "REROUTE", "NORMAL"]
