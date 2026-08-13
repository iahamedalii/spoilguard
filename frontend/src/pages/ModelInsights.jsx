import { useEffect, useState } from "react";
import { getModelMetrics } from "../services/api";

export default function ModelInsights() {
  const [metrics, setMetrics] = useState(null);

  useEffect(() => {
    getModelMetrics().then(setMetrics).catch(() => {});
  }, []);

  if (!metrics) return <div>Loading model metrics...</div>;

  return (
    <div>
      <h1 style={{ marginBottom: "1.5rem" }}>Model Insights</h1>

      <h2 style={{ fontSize: "1.05rem", marginBottom: "0.6rem" }}>Model Comparison</h2>
      <div style={{ background: "white", borderRadius: 10, overflow: "hidden", boxShadow: "0 1px 3px rgba(0,0,0,0.1)", marginBottom: "1.5rem" }}>
        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.85rem" }}>
          <thead>
            <tr style={{ background: "#f1f5f9", textAlign: "left" }}>
              <th style={cellStyle}>Model</th><th style={cellStyle}>Test RMSE</th><th style={cellStyle}>Test ROC-AUC</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(metrics.model_comparison || {}).map(([name, m]) => (
              <tr key={name} style={{ borderTop: "1px solid #f1f5f9" }}>
                <td style={cellStyle}>{name}</td>
                <td style={cellStyle}>{m.test_rmse}</td>
                <td style={cellStyle}>{m.test_roc_auc}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h2 style={{ fontSize: "1.05rem", marginBottom: "0.6rem" }}>MC Dropout Calibration</h2>
      <div style={{ display: "flex", gap: "1rem", marginBottom: "1.5rem" }}>
        <MetricCard label="Expected Calibration Error" value={metrics.mc_dropout_calibration?.ece} />
        <MetricCard label="Operating N (passes)" value={metrics.mc_dropout_calibration?.chosen_n_passes} />
      </div>

      <h2 style={{ fontSize: "1.05rem", marginBottom: "0.6rem" }}>Sensor Anomaly Detection</h2>
      <div style={{ display: "flex", gap: "1rem" }}>
        <MetricCard label="Precision" value={metrics.anomaly_detection?.precision} />
        <MetricCard label="Recall" value={metrics.anomaly_detection?.recall} />
        <MetricCard label="F1" value={metrics.anomaly_detection?.f1} />
      </div>
    </div>
  );
}

function MetricCard({ label, value }) {
  return (
    <div style={{ background: "white", borderRadius: 10, padding: "1rem", boxShadow: "0 1px 3px rgba(0,0,0,0.1)" }}>
      <div style={{ fontSize: "0.8rem", color: "#64748b" }}>{label}</div>
      <div style={{ fontSize: "1.3rem", fontWeight: 700 }}>{value}</div>
    </div>
  );
}

const cellStyle = { padding: "0.6rem 1rem" };
