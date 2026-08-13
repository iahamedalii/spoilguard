"""
Milestone 8, Part A: Build the transportation graph + warehouse seed data.

Nodes: 25 distribution hubs (lat/lon within a realistic regional bounding
box), a subset of which are cold-storage warehouses with capacity/
availability. Edges: connect each node to its ~4 nearest neighbors (a
realistic road-network topology -- not fully connected, not a simple
grid), weighted by haversine distance in km.
"""
import json
import math
import numpy as np
import networkx as nx
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
DOCS_DIR = BASE / "docs"
DATA_DIR = BASE / "data" / "processed"

RNG = np.random.default_rng(99)
N_NODES = 25
N_WAREHOUSES = 8
K_NEAREST = 4

# Bounding box roughly covering a regional distribution area (India, since
# the reference dataset's cold-storage use case targets similar contexts)
LAT_RANGE = (12.5, 19.5)
LON_RANGE = (74.5, 80.5)


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def main():
    node_names = [f"Hub_{i}" for i in range(N_NODES)]
    coords = {
        name: (RNG.uniform(*LAT_RANGE), RNG.uniform(*LON_RANGE))
        for name in node_names
    }

    G = nx.Graph()
    for name, (lat, lon) in coords.items():
        G.add_node(name, lat=lat, lon=lon)

    # connect each node to its K nearest neighbors (realistic sparse road network)
    for name in node_names:
        lat1, lon1 = coords[name]
        dists = sorted(
            ((haversine_km(lat1, lon1, coords[o][0], coords[o][1]), o) for o in node_names if o != name),
        )
        for dist, other in dists[:K_NEAREST]:
            G.add_edge(name, other, distance_km=round(dist, 2))

    if not nx.is_connected(G):
        components = list(nx.connected_components(G))
        for i in range(len(components) - 1):
            a = next(iter(components[i]))
            b = next(iter(components[i + 1]))
            lat1, lon1 = coords[a]
            lat2, lon2 = coords[b]
            G.add_edge(a, b, distance_km=round(haversine_km(lat1, lon1, lat2, lon2), 2))

    assert nx.is_connected(G), "Graph must be connected for routing to always find a path"

    # Designate a subset of nodes as cold-storage warehouses
    warehouse_nodes = RNG.choice(node_names, size=N_WAREHOUSES, replace=False)
    warehouses = []
    for i, name in enumerate(warehouse_nodes):
        lat, lon = coords[name]
        warehouses.append({
            "warehouse_id": i + 1,
            "name": f"ColdStorage_{name}",
            "node": name,
            "latitude": lat,
            "longitude": lon,
            "storage_capacity": int(RNG.integers(50, 300)),
            "is_available": bool(RNG.random() > 0.15),  # ~85% available, realistic
        })

    graph_data = {
        "nodes": {name: {"lat": lat, "lon": lon} for name, (lat, lon) in coords.items()},
        "edges": [{"source": u, "target": v, "distance_km": d["distance_km"]} for u, v, d in G.edges(data=True)],
    }
    (DATA_DIR / "transport_graph.json").write_text(json.dumps(graph_data, indent=2))
    (DATA_DIR / "warehouses_seed.json").write_text(json.dumps(warehouses, indent=2))

    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges, connected={nx.is_connected(G)}")
    print(f"Warehouses: {len(warehouses)}, available: {sum(w['is_available'] for w in warehouses)}")
    print(f"Saved -> {DATA_DIR / 'transport_graph.json'}")
    print(f"Saved -> {DATA_DIR / 'warehouses_seed.json'}")

if __name__ == "__main__":
    main()
