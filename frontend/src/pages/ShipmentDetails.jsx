import { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from "recharts";
import { getSensorData, getPredictions, getShipmentEvents, getRoutes, predict } from "../services/api";

const CONFIDENCE_COLOR = { HIGH: "#16a34a", MEDIUM: "#d97706", LOW: "#dc2626" };

export default function ShipmentDetails() {
  const { id } = useParams();
  const [readings, setReadings] = useState([]);
  const [predictions, setPredictions] = useState([]);
  const [events, setEvents] = useState([]);
  const [routes, setRoutes] = useState([]);

  const load = () => {
    getSensorData(id).then(setReadings).catch(() => {});
    getPredictions(id).then(setPredictions).catch(() => {});
    getShipmentEvents(id).then(setEvents).catch(() => {});
    getRoutes(id).then(setRoutes).catch(() => {});
  };

  useEffect(load, [id]);

  const latestPrediction = predictions[0];
  const chartData = readings.map((r, i) => ({ step: i, temperature: r.temperature_c, humidity: r.humidity_pct, fault: r.is_sensor_fault }));

  return (
    <div>
      <h1 style={{ marginBottom: "0.3rem" }}>Shipment #{id}</h1>
      <button onClick={async () => { await predict(id); load(); }} style={{ marginBottom: "1.5rem", padding: "0.5rem 1rem", background: "#0f172a", color: "white", border: "none", borderRadius: 6, cursor: "pointer", fontSize: "0.85rem" }}>
        Run Prediction Now
      </button>

      {latestPrediction && (
        <div style={{ display: "flex", gap: "1rem", marginBottom: "1.5rem" }}>
          <MetricCard label="Spoilage Risk" value={latestPrediction.spoilage_risk?.toFixed(3)} />
          <MetricCard label="Uncertainty" value={latestPrediction.uncertainty?.toFixed(4)} />
          <div style={{ background: "white", borderRadius: 10, padding: "1rem", boxShadow: "0 1px 3px rgba(0,0,0,0.1)" }}>
            <div style={{ fontSize: "0.8rem", color: "#64748b" }}>Confidence</div>
            <div style={{ fontSize: "1.2rem", fontWeight: 700, color: CONFIDENCE_COLOR[latestPrediction.confidence_level] || "#0f172a" }}>
              {latestPrediction.confidence_level}
            </div>
          </div>
        </div>
      )}

      <h2 style={{ fontSize: "1.1rem", marginBottom: "0.8rem" }}>Sensor History</h2>
      <div style={{ background: "white", borderRadius: 10, padding: "1rem", boxShadow: "0 1px 3px rgba(0,0,0,0.1)", marginBottom: "1.5rem", height: 300 }}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={chartData}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="step" />
            <YAxis />
            <Tooltip />
            <Legend />
            <Line type="monotone" dataKey="temperature" stroke="#dc2626" dot={false} name="Temp (°C)" />
            <Line type="monotone" dataKey="humidity" stroke="#2563eb" dot={false} name="Humidity (%)" />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {routes.length > 0 && (
        <>
          <h2 style={{ fontSize: "1.1rem", marginBottom: "0.8rem" }}>Before / After Reroute Comparison</h2>
          {routes.map((r) => (
            <div key={r.route_id} style={{ background: "white", borderRadius: 10, padding: "1rem", boxShadow: "0 1px 3px rgba(0,0,0,0.1)", marginBottom: "1rem" }}>
              <div style={{ display: "flex", justifyContent: "space-between" }}>
                <div><b>Original ETA:</b> {r.original_eta_minutes} min</div>
                <div><b>New ETA:</b> {r.estimated_arrival_minutes} min</div>
                <div><b>Risk Reduction:</b> {r.risk_reduction_pct}%</div>
              </div>
              <div style={{ marginTop: "0.5rem", fontSize: "0.85rem", color: "#64748b" }}>
                Rerouted to <b>{r.recommended_destination}</b> ({r.distance_km} km) — status: {r.status}
              </div>
            </div>
          ))}
        </>
      )}

      <h2 style={{ fontSize: "1.1rem", margin: "1.5rem 0 0.8rem" }}>Event Timeline</h2>
      <div style={{ background: "white", borderRadius: 10, padding: "1rem", boxShadow: "0 1px 3px rgba(0,0,0,0.1)" }}>
        {events.map((e) => (
          <div key={e.event_id} style={{ padding: "0.6rem 0", borderBottom: "1px solid #f1f5f9", fontSize: "0.85rem" }}>
            <b>{e.event_type}</b> — {e.description}
            <div style={{ color: "#94a3b8", fontSize: "0.75rem" }}>{new Date(e.timestamp).toLocaleString()}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

function MetricCard({ label, value }) {
  return (
    <div style={{ background: "white", borderRadius: 10, padding: "1rem", boxShadow: "0 1px 3px rgba(0,0,0,0.1)" }}>
      <div style={{ fontSize: "0.8rem", color: "#64748b" }}>{label}</div>
      <div style={{ fontSize: "1.2rem", fontWeight: 700 }}>{value}</div>
    </div>
  );
}
