import { useEffect, useState } from "react";
import { getShipments, getAlerts } from "../services/api";
import { useLiveUpdates } from "../hooks/useLiveUpdates";

const STATUS_COLORS = { NORMAL: "#16a34a", WARN: "#d97706", MONITOR: "#2563eb", REROUTE: "#dc2626", FLAG_SENSOR_FAULT: "#7c3aed" };

export default function Overview() {
  const [shipments, setShipments] = useState([]);
  const [totalShipments, setTotalShipments] = useState(0);
  const [alerts, setAlerts] = useState([]);
  const liveEvents = useLiveUpdates();

  useEffect(() => {
    getShipments({ per_page: 100 })
      .then((d) => {
        setShipments(d.items);
        setTotalShipments(d.total ?? d.items.length);
      })
      .catch(() => {});
    getAlerts({ per_page: 100 }).then((d) => setAlerts(d.items)).catch(() => {});
  }, [liveEvents.length]);

  const actionCounts = alerts.reduce((acc, a) => {
    acc[a.action_taken] = (acc[a.action_taken] || 0) + 1;
    return acc;
  }, {});

  return (
    <div>
      <h1 style={{ marginBottom: "0.3rem" }}>Fleet Overview</h1>
      <p style={{ color: "#64748b", marginBottom: "1.5rem" }}>Live via WebSocket — {liveEvents.length} events received this session</p>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))", gap: "1rem", marginBottom: "2rem" }}>
        <StatCard label="Total Shipments" value={totalShipments} />
        {Object.entries(actionCounts).map(([action, count]) => (
          <StatCard key={action} label={action} value={count} color={STATUS_COLORS[action]} />
        ))}
      </div>

      <h2 style={{ fontSize: "1.1rem", marginBottom: "0.8rem" }}>Shipments</h2>
      <div style={{ background: "white", borderRadius: 10, overflow: "hidden", boxShadow: "0 1px 3px rgba(0,0,0,0.1)" }}>
        <table style={{ width: "100%", borderCollapse: "collapse" }}>
          <thead>
            <tr style={{ background: "#f1f5f9", textAlign: "left" }}>
              {["ID", "Cargo", "Source", "Destination", "Status", "Created"].map((h) => (
                <th key={h} style={{ padding: "0.7rem 1rem", fontSize: "0.8rem", color: "#64748b" }}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shipments.map((s) => (
              <tr key={s.shipment_id} style={{ borderTop: "1px solid #f1f5f9" }}>
                <td style={cellStyle}>#{s.shipment_id}</td>
                <td style={cellStyle}>{s.cargo_type}</td>
                <td style={cellStyle}>{s.source_location}</td>
                <td style={cellStyle}>{s.destination_location}</td>
                <td style={cellStyle}>{s.status}</td>
                <td style={cellStyle}>{s.created_at ? new Date(s.created_at).toLocaleString() : "-"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h2 style={{ fontSize: "1.1rem", margin: "2rem 0 0.8rem" }}>Live Event Stream</h2>
      <div style={{ background: "#0f172a", color: "#e2e8f0", borderRadius: 10, padding: "1rem", fontFamily: "monospace", fontSize: "0.8rem", maxHeight: 240, overflowY: "auto" }}>
        {liveEvents.length === 0 && <div style={{ color: "#64748b" }}>Waiting for live events...</div>}
        {liveEvents.map((e, i) => (
          <div key={i} style={{ padding: "2px 0" }}>
            <span style={{ color: "#38bdf8" }}>[{e.type}]</span> shipment_id={e.data.shipment_id} {e.type === "prediction" ? `action=${e.data.action} risk=${e.data.spoilage_risk}` : ""}
          </div>
        ))}
      </div>
    </div>
  );
}

function StatCard({ label, value, color }) {
  return (
    <div style={{ background: "white", borderRadius: 10, padding: "1rem", boxShadow: "0 1px 3px rgba(0,0,0,0.1)" }}>
      <div style={{ fontSize: "1.6rem", fontWeight: 700, color: color || "#0f172a" }}>{value}</div>
      <div style={{ fontSize: "0.8rem", color: "#64748b" }}>{label}</div>
    </div>
  );
}

const cellStyle = { padding: "0.7rem 1rem", fontSize: "0.85rem" };
