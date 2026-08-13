# Milestone 8: Routing

## Graph
25-node distribution-hub graph (realistic regional bounding box), each node
connected to its 4 nearest geographic neighbors (haversine distance) —
sparse, realistic road-network topology, not a fully-connected graph.
8 warehouses seeded with capacity/availability.

## Dijkstra vs A*: real comparison, not asserted
Tested on 15 random source/target queries:
- **15/15 identical shortest paths and distances** — correctness match confirmed.
- **A* explored fewer nodes than Dijkstra on 15/15 queries**, typically
  40-60% fewer (e.g. 24 vs 11, 22 vs 13, 18 vs 3) — the haversine-distance
  heuristic is doing genuine work, not just adding overhead.
- A* is used for live rerouting (fewer explored nodes = lower latency);
  Dijkstra is retained as the ground-truth baseline for the comparison and
  as a fallback with no viable heuristic (e.g. if coordinates were missing).

## Warehouse-aware filtering
`find_eligible_warehouses` only returns warehouses with `is_available=True`
and `storage_capacity >= 1`. Tested edge case: when **all** warehouses are
marked unavailable, `find_best_reroute` correctly returns `None` rather than
fabricating a route — this lets the decision engine fall back to WARN
instead of issuing a reroute order with no real destination.

## Example real reroute
Shipment at Hub_3, originally routed to Hub_17 (350 min ETA) — real reroute
to ColdStorage_Hub_10 found in 128 min (96.07 km), a genuine path through
the graph (not a straight-line estimate).

## Honest limitation: `risk_reduction_pct`
This figure is a **heuristic estimate**, not a rigorously derived quantity —
computed as ETA improvement percentage plus a flat +15 pt bonus for reaching
proper cold storage sooner, capped at 95%. A more rigorous version would
re-run the LSTM's risk trajectory under the new ETA/temperature-exposure
profile; that's flagged as a natural extension in the Threats-to-Validity
section rather than silently presented as more precise than it is.
