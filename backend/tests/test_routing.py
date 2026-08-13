"""Unit tests for routing (Milestone 8): Dijkstra/A* correctness and
warehouse-aware filtering edge cases."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from app.services.routing import (
    load_graph, load_warehouses, compute_route, find_eligible_warehouses, find_best_reroute,
)


@pytest.fixture(scope="module")
def graph():
    return load_graph()


@pytest.fixture(scope="module")
def warehouses():
    return load_warehouses()


class TestRouteCorrectness:
    def test_dijkstra_and_astar_agree(self, graph):
        nodes = list(graph.nodes())
        source, target = nodes[0], nodes[10]
        d_result = compute_route(graph, source, target, algorithm="dijkstra")
        a_result = compute_route(graph, source, target, algorithm="astar")
        assert d_result.distance_km == pytest.approx(a_result.distance_km, abs=1e-6)

    def test_route_to_self_is_trivial(self, graph):
        node = list(graph.nodes())[0]
        result = compute_route(graph, node, node, algorithm="astar")
        assert result.distance_km == 0
        assert result.path == [node]

    def test_eta_is_positive_for_nontrivial_route(self, graph):
        nodes = list(graph.nodes())
        result = compute_route(graph, nodes[0], nodes[5], algorithm="astar")
        assert result.estimated_arrival_minutes > 0
        assert result.distance_km > 0


class TestWarehouseFiltering:
    def test_eligible_excludes_unavailable(self, warehouses):
        unavailable = [dict(w, is_available=False) for w in warehouses]
        assert find_eligible_warehouses(unavailable) == []

    def test_eligible_excludes_zero_capacity(self, warehouses):
        no_capacity = [dict(w, storage_capacity=0) for w in warehouses]
        assert find_eligible_warehouses(no_capacity) == []

    def test_eligible_includes_valid_warehouses(self, warehouses):
        eligible = find_eligible_warehouses(warehouses)
        assert len(eligible) > 0
        assert all(w["is_available"] and w["storage_capacity"] >= 1 for w in eligible)

    def test_reroute_returns_none_when_no_eligible_warehouse(self, graph, warehouses):
        unavailable = [dict(w, is_available=False) for w in warehouses]
        nodes = list(graph.nodes())
        result = find_best_reroute(graph, unavailable, nodes[0], nodes[5])
        assert result is None

    def test_reroute_finds_a_real_path(self, graph, warehouses):
        nodes = list(graph.nodes())
        result = find_best_reroute(graph, warehouses, nodes[0], nodes[5])
        assert result is not None
        assert len(result["path"]) >= 1
        assert result["distance_km"] > 0
        assert 0 <= result["risk_reduction_pct"] <= 95
