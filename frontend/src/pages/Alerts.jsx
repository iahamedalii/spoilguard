import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { getAlerts } from "../services/api";

const COLORS = { NORMAL: "#16a34a", WARN: "#d97706", MONITOR: "#2563eb", REROUTE: "#dc2626", FLAG_SENSOR_FAULT: "#7c3aed" };

export default function Alerts() {
  const [alerts, setAlerts] = useState([]);

  useEffect(() => {
    getAlerts().then((d) => setAlerts(d.items)).catch(() => {});
  }, []);

  return (
    <div>
      <h1 style={{ marginBottom: "1.5rem" }}>Alerts</h1>
      <div style={{ background: "white", borderRadius: 10, overflow: "hidden", boxShadow: "0 1px 3px rgba(0,0,0,0.1)" }}>
        {alerts.map((a) => (
          <Link key={a.alert_id} to={`/shipments/${a.shipment_id}`} style={{ textDecoration: "none", color: "inherit" }}>
            <div style={{ padding: "0.8rem 1rem", borderBottom: "1px solid #f1f5f9", display: "flex", alignItems: "center", gap: "1rem" }}>
              <div style={{ width: 10, height: 10, borderRadius: "50%", background: COLORS[a.action_taken] || "#64748b" }} />
              <div style={{ flex: 1 }}>
                <b>Shipment #{a.shipment_id}</b> — {a.action_taken}
                <div style={{ fontSize: "0.8rem", color: "#64748b" }}>
                  risk={a.risk_level} uncertainty={a.uncertainty_level} · {new Date(a.timestamp).toLocaleString()}
                </div>
              </div>
            </div>
          </Link>
        ))}
      </div>
    </div>
  );
}
