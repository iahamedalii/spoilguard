"""
Milestone 8, Part C: Verify Dijkstra vs A* produce identical shortest paths
but A* explores fewer nodes, and test the full warehouse-aware reroute flow
end-to-end, including an availability/capacity edge case.
"""
import sys
import json
import random
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / "backend"))

from app.services.routing import load_graph, load_warehouses, compute_route, find_best_reroute, find_eligible_warehouses

random.seed(11)


def main():
    G = load_graph()
    warehouses = load_warehouses()
    nodes = list(G.nodes())

    print("=== Dijkstra vs A*: 15 random source/target queries ===")
    print(f"{'source':10s} {'target':10s} {'same_path':10s} {'same_dist':10s} {'dijkstra_explored':18s} {'astar_explored':15s}")
    identical_paths = 0
    astar_wins = 0
    total_pairs = 15
    for _ in range(total_pairs):
        s, t = random.sample(nodes, 2)
        d_result = compute_route(G, s, t, algorithm="dijkstra")
        a_result = compute_route(G, s, t, algorithm="astar")
        same_path = d_result.path == a_result.path
        same_dist = abs(d_result.distance_km - a_result.distance_km) < 1e-6
        identical_paths += same_path
        astar_wins += a_result.nodes_explored < d_result.nodes_explored
        print(f"{s:10s} {t:10s} {str(same_path):10s} {str(same_dist):10s} "
              f"{d_result.nodes_explored:18d} {a_result.nodes_explored:15d}")

    print(f"\nIdentical shortest paths: {identical_paths}/{total_pairs}")
    print(f"A* explored fewer nodes than Dijkstra: {astar_wins}/{total_pairs} queries")

    # --- Warehouse-aware rerouting: full end-to-end test ---
    print("\n=== Warehouse-aware reroute test ===")
    current_node = nodes[3]
    original_dest = nodes[17]
    reroute = find_best_reroute(G, warehouses, current_node, original_dest)
    print(f"Shipment at {current_node}, originally headed to {original_dest}")
    print(f"Recommended reroute -> {reroute['recommended_warehouse']}")
    print(f"  Original ETA: {reroute['original_eta_minutes']} min")
    print(f"  New ETA:      {reroute['estimated_arrival_minutes']} min")
    print(f"  Distance:     {reroute['distance_km']} km")
    print(f"  Risk reduction (heuristic estimate): {reroute['risk_reduction_pct']}%")
    print(f"  Path: {' -> '.join(reroute['path'])}")

    # --- Edge case: what if NO warehouses are available/have capacity? ---
    print("\n=== Edge case: no eligible warehouses ===")
    unavailable_warehouses = [dict(w, is_available=False) for w in warehouses]
    result = find_best_reroute(G, unavailable_warehouses, current_node, original_dest)
    print(f"All warehouses unavailable -> find_best_reroute returns: {result}")
    assert result is None, "Should return None when no warehouse is eligible"
    print("PASS: correctly returns None, so the decision engine can fall back to WARN instead of a fake reroute")

    eligible = find_eligible_warehouses(warehouses)
    print(f"\nEligible warehouses (available + capacity>=1) out of {len(warehouses)} total: {len(eligible)}")

if __name__ == "__main__":
    main()
