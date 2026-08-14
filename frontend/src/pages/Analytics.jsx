import { useEffect, useState } from "react";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from "recharts";
import { getAlerts } from "../services/api";

const COLORS = { NORMAL: "#16a34a", WARN: "#d97706", MONITOR: "#2563eb", REROUTE: "#dc2626", FLAG_SENSOR_FAULT: "#7c3aed" };

export default function Analytics() {
  const [alerts, setAlerts] = useState([]);

  useEffect(() => {
    getAlerts().then((d) => setAlerts(d.items)).catch(() => {});
  }, []);

  const counts = alerts.reduce((acc, a) => {
    acc[a.action_taken] = (acc[a.action_taken] || 0) + 1;
    return acc;
  }, {});
  const chartData = Object.entries(counts).map(([action, count]) => ({ action, count }));

  return (
    <div>
      <h1 style={{ marginBottom: "1.5rem" }}>Analytics</h1>
      <div style={{ background: "white", borderRadius: 10, padding: "1rem", boxShadow: "0 1px 3px rgba(0,0,0,0.1)", height: 320 }}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={chartData}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="action" />
            <YAxis />
            <Tooltip />
            <Bar dataKey="count">
              {chartData.map((entry) => (
                <Cell key={entry.action} fill={COLORS[entry.action] || "#64748b"} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
