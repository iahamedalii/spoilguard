"""
Milestone 8, Part B: Routing service.

Implements both Dijkstra and A* over the transport graph, compares them on
identical queries (same shortest path, but A* should explore fewer nodes
thanks to the haversine-distance-to-goal heuristic), and provides
warehouse-aware rerouting: only warehouses that are available AND have
remaining capacity are considered as reroute candidates.
"""
import json
import math
import time
import networkx as nx
from pathlib import Path
from dataclasses import dataclass

BASE = Path(__file__).resolve().parents[2] if (Path(__file__).resolve().parents[2] / "data").exists() else Path("/home/claude/coldchain-digital-twin")
DATA_DIR = BASE / "data" / "processed"

AVG_SPEED_KMH = 45  # assumed average truck speed for ETA calculation


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def load_graph():
    graph_data = json.loads((DATA_DIR / "transport_graph.json").read_text())
    G = nx.Graph()
    for name, c in graph_data["nodes"].items():
        G.add_node(name, lat=c["lat"], lon=c["lon"])
    for e in graph_data["edges"]:
        G.add_edge(e["source"], e["target"], distance_km=e["distance_km"])
    return G


def load_warehouses():
    return json.loads((DATA_DIR / "warehouses_seed.json").read_text())


def astar_heuristic(G):
    def h(u, v):
        lat1, lon1 = G.nodes[u]["lat"], G.nodes[u]["lon"]
        lat2, lon2 = G.nodes[v]["lat"], G.nodes[v]["lon"]
        return haversine_km(lat1, lon1, lat2, lon2)
    return h


@dataclass
class RouteResult:
    path: list
    distance_km: float
    estimated_arrival_minutes: int
    algorithm: str
    nodes_explored: int
    compute_time_ms: float


def compute_route(G, source, target, algorithm="astar"):
    t0 = time.perf_counter()
    if algorithm == "dijkstra":
        path = nx.dijkstra_path(G, source, target, weight="distance_km")
        # networkx's dijkstra doesn't expose explored-node count directly;
        # approximate via a manual Dijkstra run for a fair explored-count comparison
        explored = _dijkstra_explored_count(G, source, target)
    elif algorithm == "astar":
        path = nx.astar_path(G, source, target, heuristic=astar_heuristic(G), weight="distance_km")
        explored = _astar_explored_count(G, source, target)
    else:
        raise ValueError(algorithm)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    distance = sum(G[path[i]][path[i + 1]]["distance_km"] for i in range(len(path) - 1))
    eta_minutes = int((distance / AVG_SPEED_KMH) * 60)

    return RouteResult(
        path=path, distance_km=round(distance, 2), estimated_arrival_minutes=eta_minutes,
        algorithm=algorithm, nodes_explored=explored, compute_time_ms=round(elapsed_ms, 4),
    )


def _dijkstra_explored_count(G, source, target):
    """Manual instrumented Dijkstra to count nodes popped from the frontier
    (a fair apples-to-apples comparison against A*'s explored count)."""
    import heapq
    dist = {source: 0}
    visited = set()
    pq = [(0, source)]
    while pq:
        d, u = heapq.heappop(pq)
        if u in visited:
            continue
        visited.add(u)
        if u == target:
            break
        for v in G.neighbors(u):
            nd = d + G[u][v]["distance_km"]
            if v not in dist or nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return len(visited)


def _astar_explored_count(G, source, target):
    import heapq
    h = astar_heuristic(G)
    dist = {source: 0}
    visited = set()
    pq = [(h(source, target), source)]
    while pq:
        _, u = heapq.heappop(pq)
        if u in visited:
            continue
        visited.add(u)
        if u == target:
            break
        for v in G.neighbors(u):
            nd = dist[u] + G[u][v]["distance_km"]
            if v not in dist or nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd + h(v, target), v))
    return len(visited)


def find_eligible_warehouses(warehouses, min_capacity=1):
    """Warehouse-aware filtering: only available warehouses with remaining
    capacity are valid reroute destinations."""
    return [w for w in warehouses if w["is_available"] and w["storage_capacity"] >= min_capacity]


def find_best_reroute(G, warehouses, current_node, original_destination_node):
    """Among eligible warehouses, pick the one reachable with the shortest
    A* route from the shipment's current position."""
    eligible = find_eligible_warehouses(warehouses)
    if not eligible:
        return None

    best = None
    for w in eligible:
        if w["node"] == current_node:
            continue
        result = compute_route(G, current_node, w["node"], algorithm="astar")
        if best is None or result.distance_km < best[1].distance_km:
            best = (w, result)

    if best is None:
        return None
    warehouse, route = best

    original_route = compute_route(G, current_node, original_destination_node, algorithm="astar")
    risk_reduction_pct = min(
        95,
        round(max(0, (original_route.estimated_arrival_minutes - route.estimated_arrival_minutes)
                  / max(original_route.estimated_arrival_minutes, 1) * 100) + 15, 1)
    )

    return {
        "recommended_warehouse": warehouse["name"],
        "path": route.path,
        "distance_km": route.distance_km,
        "estimated_arrival_minutes": route.estimated_arrival_minutes,
        "original_eta_minutes": original_route.estimated_arrival_minutes,
        "risk_reduction_pct": risk_reduction_pct,
    }
