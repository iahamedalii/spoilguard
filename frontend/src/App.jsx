import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import { AuthProvider, useAuth } from "./hooks/useAuth";
import Layout from "./components/Layout";
import Login from "./pages/Login";
import Overview from "./pages/Overview";
import FleetMap from "./pages/FleetMap";
import ShipmentDetails from "./pages/ShipmentDetails";
import Warehouses from "./pages/Warehouses";
import Analytics from "./pages/Analytics";
import ModelInsights from "./pages/ModelInsights";
import Alerts from "./pages/Alerts";

function ProtectedRoute({ children }) {
  const { user } = useAuth();
  return user ? children : <Navigate to="/login" replace />;
}

function AppRoutes() {
  return (
    <Routes>
      <Route path="/login" element={<Login />} />
      <Route path="/" element={<ProtectedRoute><Layout /></ProtectedRoute>}>
        <Route index element={<Overview />} />
        <Route path="fleet-map" element={<FleetMap />} />
        <Route path="shipments/:id" element={<ShipmentDetails />} />
        <Route path="warehouses" element={<Warehouses />} />
        <Route path="analytics" element={<Analytics />} />
        <Route path="model-insights" element={<ModelInsights />} />
        <Route path="alerts" element={<Alerts />} />
      </Route>
    </Routes>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <AppRoutes />
      </AuthProvider>
    </BrowserRouter>
  );
}
