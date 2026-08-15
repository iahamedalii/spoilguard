import { useEffect, useState } from "react";
import { MapContainer, TileLayer, Marker, Popup, Polyline, CircleMarker } from "react-leaflet";
import { getWarehouses, getShipments, getGraphNodes, getRoutes, getOriginalPath } from "../services/api";
import "leaflet/dist/leaflet.css";

export default function FleetMap() {
  const [warehouses, setWarehouses] = useState([]);
  const [plannedLines, setPlannedLines] = useState([]);
  const [rerouteLines, setRerouteLines] = useState([]);
  const [shipmentPoints, setShipmentPoints] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    async function load() {
      setLoading(true);
      const [warehousesData, nodesData, shipmentsData] = await Promise.all([
        getWarehouses(),
        getGraphNodes(),
        getShipments({ per_page: 100 }),
      ]);
      setWarehouses(warehousesData);

      const toCoords = (path) =>
        path.map((name) => nodesData[name]).filter(Boolean).map((n) => [n.lat, n.lon]);

      // Fetch every shipment's origin/destination, planned route, and reroute
      // status ALL AT ONCE (Promise.all) instead of one-at-a-time -- this is
      // what makes the map load fast regardless of how many shipments exist.
      const results = await Promise.all(
        shipmentsData.items.map(async (shipment) => {
          const originNode = nodesData[shipment.source_location];
          const destNode = nodesData[shipment.destination_location];
          const point = originNode && destNode
            ? {
                shipmentId: shipment.shipment_id,
                origin: [originNode.lat, originNode.lon],
                destination: [destNode.lat, destNode.lon],
                originName: shipment.source_location,
                destName: shipment.destination_location,
              }
            : null;

          const [plannedResult, rerouteResult] = await Promise.all([
            getOriginalPath(shipment.source_location, shipment.destination_location).catch(() => null),
            getRoutes(shipment.shipment_id).catch(() => []),
          ]);

          const plannedCoords = plannedResult ? toCoords(plannedResult.path) : [];
          const plannedLine = plannedCoords.length > 1
            ? { shipmentId: shipment.shipment_id, coords: plannedCoords }
            : null;

          const rerouteCoords = rerouteResult.length > 0 ? toCoords(rerouteResult[0].path.split(",")) : [];
          const rerouteLine = rerouteCoords.length > 1
            ? { shipmentId: shipment.shipment_id, coords: rerouteCoords, destination: rerouteResult[0].recommended_destination }
            : null;

          return { point, plannedLine, rerouteLine };
        })
      );

      setPlannedLines(results.map((r) => r.plannedLine).filter(Boolean));
      setRerouteLines(results.map((r) => r.rerouteLine).filter(Boolean));
      setShipmentPoints(results.map((r) => r.point).filter(Boolean));
      setLoading(false);
    }
    load().catch(() => setLoading(false));
  }, []);

  const center = warehouses.length ? [warehouses[0].latitude, warehouses[0].longitude] : [16, 77.5];

  return (
    <div>
      <h1 style={{ marginBottom: "0.3rem" }}>Live Fleet Map</h1>
      <p style={{ color: "#64748b", marginBottom: "0.3rem" }}>
        <span style={{ color: "#16a34a" }}>●</span> Shipment origin &nbsp;
        <span style={{ color: "#000" }}>●</span> Shipment destination &nbsp;
        <span style={{ color: "#2563eb" }}>■</span> Planned route &nbsp;
        <span style={{ color: "#dc2626" }}>■</span> Rerouted &nbsp;
        📍 Warehouse
        {loading && <span style={{ marginLeft: 12, color: "#94a3b8" }}>Loading routes…</span>}
      </p>
      <p style={{ color: "#94a3b8", fontSize: "0.78rem", marginBottom: "1rem", maxWidth: 700 }}>
        Note: routes are computed on a synthetic 25-node graph (nearest-neighbor
        connections between randomly placed hubs), used to demonstrate the
        Dijkstra/A* pathfinding algorithms — not a real road network, so paths
        may not resemble realistic driving routes.
      </p>
      <div style={{ borderRadius: 10, overflow: "hidden", boxShadow: "0 1px 3px rgba(0,0,0,0.1)", height: 500 }}>
        <MapContainer center={center} zoom={7} style={{ height: "100%", width: "100%" }}>
          <TileLayer url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" attribution="&copy; OpenStreetMap contributors" />

          {warehouses.map((w) => (
            <Marker key={w.warehouse_id} position={[w.latitude, w.longitude]}>
              <Popup>
                <b>{w.name}</b><br />
                Capacity: {w.storage_capacity}<br />
                {w.is_available ? "Available" : "Unavailable"}
              </Popup>
            </Marker>
          ))}

          {shipmentPoints.map((p) => (
            <span key={p.shipmentId}>
              <CircleMarker center={p.origin} radius={7} pathOptions={{ color: "#16a34a", fillColor: "#16a34a", fillOpacity: 0.9 }}>
                <Popup>Shipment #{p.shipmentId} — origin ({p.originName})</Popup>
              </CircleMarker>
              <CircleMarker center={p.destination} radius={7} pathOptions={{ color: "#000", fillColor: "#000", fillOpacity: 0.9 }}>
                <Popup>Shipment #{p.shipmentId} — destination ({p.destName})</Popup>
              </CircleMarker>
            </span>
          ))}

          {plannedLines.map((line) => (
            <Polyline
              key={`planned-${line.shipmentId}`}
              positions={line.coords}
              pathOptions={{ color: "#2563eb", weight: 3, opacity: 0.6 }}
            >
              <Popup>Shipment #{line.shipmentId} — planned route</Popup>
            </Polyline>
          ))}

          {rerouteLines.map((line) => (
            <Polyline
              key={`reroute-${line.shipmentId}`}
              positions={line.coords}
              pathOptions={{ color: "#dc2626", weight: 4, opacity: 0.9 }}
            >
              <Popup>Shipment #{line.shipmentId} — REROUTED to {line.destination}</Popup>
            </Polyline>
          ))}
        </MapContainer>
      </div>
    </div>
  );
}