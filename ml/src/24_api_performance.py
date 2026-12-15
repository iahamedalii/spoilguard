"""
Research paper analysis: real API latency/throughput measurement.

Measures the /api/predict endpoint (heaviest: LSTM + MC Dropout inference +
decision engine + DB writes) and /api/routing/path (lightweight: A* over
the in-memory graph, no DB), plus raw PostgreSQL query latency directly --
matching Section IV.E's requested metrics exactly.

Run with the Flask backend already running (python run.py) and the admin
user seeded (python seed.py). Usage:  python 24_api_performance.py

Settings below match the run reported in the paper. The only differences from
the original run are that the database settings and output path are now
configurable (defaults are the values used originally).
"""
import os
import time
import json
import statistics
import threading
import requests
import psycopg2

API_BASE = os.environ.get("API_BASE", "http://localhost:5000/api")
N_SEQUENTIAL_SAMPLES = 60
N_CONCURRENT_THREADS = 5
N_REQUESTS_PER_THREAD = 4

DB_HOST = os.environ.get("DB_HOST", "localhost")
DB_NAME = os.environ.get("DB_NAME", "coldchain_solo_db")
DB_USER = os.environ.get("DB_USER", "coldchain_app")
DB_PASSWORD = os.environ.get("DB_PASSWORD", "coldchainpw123")
OUTPUT_PATH = os.environ.get("OUTPUT_PATH", "api_performance.json")


def login():
    r = requests.post(f"{API_BASE}/auth/login", json={"username": "admin", "password": "admin123"})
    return r.json()["token"]


def setup_shipment(token):
    headers = {"Authorization": f"Bearer {token}"}
    r = requests.post(f"{API_BASE}/shipments", headers=headers,
                       json={"cargo_type": "Orange", "source_location": "Hub_0", "destination_location": "Hub_1"})
    shipment_id = r.json()["shipment_id"]
    # feed 12 readings so the LSTM window is full for a real /predict call
    for i in range(12):
        requests.post(f"{API_BASE}/sensor-data", headers=headers, json={
            "shipment_id": shipment_id, "temperature_c": 23 + i * 0.1,
            "humidity_pct": 88, "light_lux": 12, "co2_ppm": 360,
        })
    return shipment_id


def percentiles(latencies_ms):
    s = sorted(latencies_ms)
    n = len(s)
    return {
        "median_ms": round(statistics.median(s), 2),
        "p95_ms": round(s[int(n * 0.95) - 1], 2),
        "p99_ms": round(s[min(int(n * 0.99), n - 1) - 1], 2) if n >= 100 else round(s[-1], 2),
        "min_ms": round(s[0], 2),
        "max_ms": round(s[-1], 2),
        "mean_ms": round(statistics.mean(s), 2),
    }


def measure_sequential(token, shipment_id, endpoint, method="GET", body=None):
    headers = {"Authorization": f"Bearer {token}"}
    latencies = []
    for _ in range(N_SEQUENTIAL_SAMPLES):
        t0 = time.perf_counter()
        if method == "POST":
            requests.post(f"{API_BASE}{endpoint}", headers=headers, json=body)
        else:
            requests.get(f"{API_BASE}{endpoint}", headers=headers)
        latencies.append((time.perf_counter() - t0) * 1000)
    return latencies


def measure_db_query_latency(n=60):
    latencies = []
    conn = psycopg2.connect(host=DB_HOST, dbname=DB_NAME, user=DB_USER, password=DB_PASSWORD)
    cur = conn.cursor()
    for _ in range(n):
        t0 = time.perf_counter()
        cur.execute("SELECT * FROM sensor_readings ORDER BY timestamp DESC LIMIT 20;")
        cur.fetchall()
        latencies.append((time.perf_counter() - t0) * 1000)
    cur.close()
    conn.close()
    return latencies


def measure_throughput(token, shipment_id):
    headers = {"Authorization": f"Bearer {token}"}
    counter = {"completed": 0}
    lock = threading.Lock()

    def worker():
        for _ in range(N_REQUESTS_PER_THREAD):
            requests.post(f"{API_BASE}/predict", headers=headers, json={"shipment_id": shipment_id})
            with lock:
                counter["completed"] += 1

    threads = [threading.Thread(target=worker) for _ in range(N_CONCURRENT_THREADS)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.perf_counter() - t0

    total_requests = N_CONCURRENT_THREADS * N_REQUESTS_PER_THREAD
    return {
        "concurrent_threads": N_CONCURRENT_THREADS,
        "requests_per_thread": N_REQUESTS_PER_THREAD,
        "total_requests": total_requests,
        "elapsed_seconds": round(elapsed, 3),
        "throughput_req_per_sec": round(total_requests / elapsed, 2),
    }


def main():
    token = login()
    shipment_id = setup_shipment(token)
    print(f"Test shipment: {shipment_id}")

    print(f"\n=== /api/predict latency ({N_SEQUENTIAL_SAMPLES} sequential requests) ===")
    predict_latencies = measure_sequential(token, shipment_id, "/predict", method="POST", body={"shipment_id": shipment_id})
    predict_stats = percentiles(predict_latencies)
    for k, v in predict_stats.items():
        print(f"  {k}: {v}")

    print(f"\n=== /api/routing/path latency ({N_SEQUENTIAL_SAMPLES} sequential requests) ===")
    path_latencies = []
    headers = {"Authorization": f"Bearer {token}"}
    for _ in range(N_SEQUENTIAL_SAMPLES):
        t0 = time.perf_counter()
        requests.get(f"{API_BASE}/routing/path?source=Hub_0&destination=Hub_15", headers=headers)
        path_latencies.append((time.perf_counter() - t0) * 1000)
    path_stats = percentiles(path_latencies)
    for k, v in path_stats.items():
        print(f"  {k}: {v}")

    print(f"\n=== Raw PostgreSQL query latency ({N_SEQUENTIAL_SAMPLES} queries) ===")
    db_latencies = measure_db_query_latency(N_SEQUENTIAL_SAMPLES)
    db_stats = percentiles(db_latencies)
    for k, v in db_stats.items():
        print(f"  {k}: {v}")

    print(f"\n=== Throughput under concurrent load ({N_CONCURRENT_THREADS} threads x {N_REQUESTS_PER_THREAD} requests) ===")
    throughput_stats = measure_throughput(token, shipment_id)
    for k, v in throughput_stats.items():
        print(f"  {k}: {v}")

    results = {
        "predict_endpoint_latency": predict_stats,
        "routing_path_endpoint_latency": path_stats,
        "postgresql_query_latency": db_stats,
        "throughput_under_load": throughput_stats,
    }
    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()