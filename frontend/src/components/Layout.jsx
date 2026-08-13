import { NavLink, Outlet, useNavigate } from "react-router-dom";
import { useAuth } from "../hooks/useAuth";

const links = [
  { to: "/", label: "Overview", end: true },
  { to: "/fleet-map", label: "Live Fleet Map" },
  { to: "/warehouses", label: "Warehouses" },
  { to: "/analytics", label: "Analytics" },
  { to: "/model-insights", label: "Model Insights" },
  { to: "/alerts", label: "Alerts" },
];

export default function Layout() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();

  return (
    <div style={{ display: "flex", minHeight: "100vh", fontFamily: "Inter, system-ui, sans-serif" }}>
      <aside style={{ width: 220, background: "#0f172a", color: "#e2e8f0", padding: "1.5rem 1rem", display: "flex", flexDirection: "column" }}>
        <div style={{ fontWeight: 700, fontSize: "1.1rem", marginBottom: "2rem", color: "#38bdf8" }}>
          ColdChain Twin
        </div>
        <nav style={{ display: "flex", flexDirection: "column", gap: 4, flex: 1 }}>
          {links.map((l) => (
            <NavLink
              key={l.to}
              to={l.to}
              end={l.end}
              style={({ isActive }) => ({
                padding: "0.6rem 0.8rem",
                borderRadius: 6,
                textDecoration: "none",
                color: isActive ? "#0f172a" : "#cbd5e1",
                background: isActive ? "#38bdf8" : "transparent",
                fontSize: "0.9rem",
                fontWeight: isActive ? 600 : 400,
              })}
            >
              {l.label}
            </NavLink>
          ))}
        </nav>
        <div style={{ borderTop: "1px solid #1e293b", paddingTop: "1rem", fontSize: "0.85rem" }}>
          <div style={{ color: "#94a3b8" }}>{user?.username} ({user?.role})</div>
          <button
            onClick={() => { logout(); navigate("/login"); }}
            style={{ marginTop: 8, background: "none", border: "1px solid #334155", color: "#e2e8f0", padding: "0.4rem 0.7rem", borderRadius: 6, cursor: "pointer", fontSize: "0.8rem" }}
          >
            Log out
          </button>
        </div>
      </aside>
      <main style={{ flex: 1, background: "#f8fafc", padding: "2rem", overflowY: "auto" }}>
        <Outlet />
      </main>
    </div>
  );
}
