import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "../hooks/useAuth";

export default function Login() {
  const [username, setUsername] = useState("admin");
  const [password, setPassword] = useState("admin123");
  const [error, setError] = useState(null);
  const { login } = useAuth();
  const navigate = useNavigate();

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError(null);
    try {
      await login(username, password);
      navigate("/");
    } catch (err) {
      if (err.response?.status === 401) {
        setError("Invalid credentials");
      } else {
        setError("Unable to connect to the backend. Please start the API and try again.");
      }
    }
  };

  return (
    <div style={{ display: "flex", minHeight: "100vh", alignItems: "center", justifyContent: "center", background: "#0f172a" }}>
      <form onSubmit={handleSubmit} style={{ background: "white", padding: "2.5rem", borderRadius: 12, width: 340, boxShadow: "0 10px 40px rgba(0,0,0,0.3)" }}>
        <h1 style={{ fontSize: "1.3rem", marginBottom: "0.3rem" }}>ColdChain Digital Twin</h1>
        <p style={{ color: "#64748b", fontSize: "0.85rem", marginBottom: "1.5rem" }}>Uncertainty-aware spoilage prediction &amp; routing</p>
        <label style={{ fontSize: "0.85rem", fontWeight: 600 }}>Username</label>
        <input value={username} onChange={(e) => setUsername(e.target.value)} style={inputStyle} />
        <label style={{ fontSize: "0.85rem", fontWeight: 600 }}>Password</label>
        <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} style={inputStyle} />
        {error && <div style={{ color: "#dc2626", fontSize: "0.85rem", marginBottom: "0.8rem" }}>{error}</div>}
        <button type="submit" style={{ width: "100%", padding: "0.7rem", background: "#0f172a", color: "white", border: "none", borderRadius: 8, fontWeight: 600, cursor: "pointer" }}>
          Log in
        </button>
      </form>
    </div>
  );
}

const inputStyle = {
  width: "100%", padding: "0.6rem", marginTop: "0.3rem", marginBottom: "1rem",
  border: "1px solid #cbd5e1", borderRadius: 6, fontSize: "0.9rem", boxSizing: "border-box",
};
