import { useEffect, useState } from "react";
import { getWarehouses } from "../services/api";

export default function Warehouses() {
  const [warehouses, setWarehouses] = useState([]);

  useEffect(() => {
    getWarehouses().then(setWarehouses).catch(() => {});
  }, []);

  return (
    <div>
      <h1 style={{ marginBottom: "1.5rem" }}>Warehouses</h1>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))", gap: "1rem" }}>
        {warehouses.map((w) => (
          <div key={w.warehouse_id} style={{ background: "white", borderRadius: 10, padding: "1rem", boxShadow: "0 1px 3px rgba(0,0,0,0.1)", borderLeft: `4px solid ${w.is_available ? "#16a34a" : "#dc2626"}` }}>
            <div style={{ fontWeight: 700 }}>{w.name}</div>
            <div style={{ fontSize: "0.85rem", color: "#64748b", marginTop: "0.3rem" }}>
              Capacity: {w.storage_capacity}<br />
              {w.latitude?.toFixed(3)}, {w.longitude?.toFixed(3)}
            </div>
            <div style={{ marginTop: "0.5rem", fontSize: "0.8rem", fontWeight: 600, color: w.is_available ? "#16a34a" : "#dc2626" }}>
              {w.is_available ? "Available" : "Unavailable"}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
