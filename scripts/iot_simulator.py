"""
Milestone 10: IoT Simulator.

Streams sensor readings for multiple shipments CONCURRENTLY (one thread per
shipment, real HTTP requests against the live Flask API -- not mocked),
with scripted behaviors:
  - "stable" shipments: readings fluctuate near a safe baseline
  - "degrading" shipments: a scripted cooling-failure event partway through
  - "fault" shipments: a scripted sensor malfunction (stuck value or spike)

10-minute real intervals are compressed to REAL_INTERVAL_SEC of wall-clock
time so a full run is watchable but still finishes in a few minutes.
"""
import json
import time
import random
import threading
import requests

API_BASE = "http://localhost:5000/api"
REAL_INTERVAL_SEC = 5
N_TIMESTEPS = 40
FRUITS = ["Orange", "Pineapple", "Banana", "Tomato"]

RESULTS_LOCK = threading.Lock()
RESULTS = []


def login():
    r = requests.post(f"{API_BASE}/auth/login", json={"username": "admin", "password": "admin123"})
    r.raise_for_status()
    return r.json()["token"]


def create_shipment(token, fruit):
    headers = {"Authorization": f"Bearer {token}"}
    src, dst = random.sample([f"Hub_{i}" for i in range(25)], 2)
    r = requests.post(f"{API_BASE}/shipments", headers=headers,
                       json={"cargo_type": fruit, "source_location": src, "destination_location": dst})
    r.raise_for_status()
    return r.json()["shipment_id"]


def send_reading(token, shipment_id, temp, hum, light, co2):
    headers = {"Authorization": f"Bearer {token}"}
    r = requests.post(f"{API_BASE}/sensor-data", headers=headers, json={
        "shipment_id": shipment_id, "temperature_c": round(temp, 2), "humidity_pct": round(hum, 2),
        "light_lux": round(light, 2), "co2_ppm": round(co2, 2),
    })
    return r.json() if r.ok else {"error": r.text}


def predict(token, shipment_id):
    headers = {"Authorization": f"Bearer {token}"}
    r = requests.post(f"{API_BASE}/predict", headers=headers, json={"shipment_id": shipment_id})
    return r.json() if r.ok else {"error": r.text}


def simulate_shipment(token, scenario, thread_idx):
    fruit = random.choice(FRUITS)
    shipment_id = create_shipment(token, fruit)

    temp, hum, light, co2 = 23.0, 88.0, 12.0, 360.0
    fail_start = random.randint(8, 14)
    fault_start = random.randint(12, 14)
    fault_len = random.randint(4, 5)
    fault_type_choice = random.choice(["stuck", "spike"])

    log = [f"[Thread {thread_idx}] shipment_id={shipment_id} fruit={fruit} scenario={scenario}"]

    for step in range(N_TIMESTEPS):
        if scenario == "degrading" and step >= fail_start:
            temp += random.uniform(0.3, 0.5)
            hum += random.uniform(0.4, 0.7)
            light += random.uniform(1.5, 3.0)
            co2 += random.uniform(4, 8)
        else:
            temp += random.uniform(-0.2, 0.2)
            hum += random.uniform(-0.5, 0.5)
            light += random.uniform(-1, 1)
            co2 += random.uniform(-3, 3)

        send_temp, send_hum = temp, hum
        if scenario == "fault" and fault_start <= step < fault_start + fault_len:
            fault_type = fault_type_choice
            if fault_type == "stuck":
                send_temp = round(temp, 1)
            else:
                send_temp, send_hum = 90.0, -5.0

        result = send_reading(token, shipment_id, send_temp, send_hum, max(0, light), max(0, co2))
        if scenario == "fault" and fault_start <= step < fault_start + fault_len and fault_type == "stuck":
            temp = send_temp  # freeze the tracked value too, so subsequent "stuck" steps repeat exactly

        if scenario == "fault" and fault_start <= step < fault_start + fault_len:
            log.append(f"  [FAULT INJECTED] step={step} type={fault_type} temp_sent={send_temp} "
                       f"hum_sent={send_hum} -> detected as fault: {result.get('is_sensor_fault')}")

        time.sleep(REAL_INTERVAL_SEC)

        should_predict = (
            step >= 11 and (
                step % 4 == 0
                or (scenario == "fault" and fault_start <= step < fault_start + fault_len + 1)
                or step == N_TIMESTEPS - 1  # always predict on the final step, so degrading
                                             # shipments get a chance to fully settle before we stop
            )
        )
        if should_predict:
            pred = predict(token, shipment_id)
            log.append(f"  step={step} temp={send_temp:.1f} fault_flag={result.get('is_sensor_fault')} "
                       f"-> action={pred.get('action')} risk={pred.get('spoilage_risk')} "
                       f"uncertainty={pred.get('uncertainty')}")

    with RESULTS_LOCK:
        RESULTS.append("\n".join(log))


def main():
    token = login()
    print("Logged in. Starting concurrent simulation of 6 shipments...")
    print(f"({N_TIMESTEPS} steps x {REAL_INTERVAL_SEC}s = ~{N_TIMESTEPS * REAL_INTERVAL_SEC // 60}m {N_TIMESTEPS * REAL_INTERVAL_SEC % 60}s per shipment)\n")

    scenarios = ["stable", "stable", "stable", "degrading", "degrading", "fault"]
    threads = []
    for i, scenario in enumerate(scenarios):
        t = threading.Thread(target=simulate_shipment, args=(token, scenario, i))
        threads.append(t)
        t.start()
        time.sleep(0.15)  # stagger thread starts slightly

    for t in threads:
        t.join()

    print("\n=== Simulation complete ===")
    for r in RESULTS:
        print(r)
        print()

if __name__ == "__main__":
    main()