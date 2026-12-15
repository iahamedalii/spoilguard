import axios from "axios";

const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:5000/api";

const client = axios.create({ baseURL: API_BASE });

client.interceptors.request.use((config) => {
  const token = localStorage.getItem("token");
  if (token) config.headers.Authorization = `Bearer ${token}`;
  return config;
});

export const login = (username, password) =>
  client.post("/auth/login", { username, password }).then((r) => r.data);

export const getOriginalPath = (source, destination) =>
  client.get(`/routing/path?source=${source}&destination=${destination}`).then((r) => r.data);

export const getShipments = (params = {}) => client.get("/shipments", { params }).then((r) => r.data);
export const createShipment = (data) => client.post("/shipments", data).then((r) => r.data);
export const getShipmentEvents = (id) => client.get(`/shipments/${id}/events`).then((r) => r.data);
export const getSensorData = (id) => client.get(`/sensor-data/${id}`).then((r) => r.data);
export const getPredictions = (id) => client.get(`/predictions/${id}`).then((r) => r.data);
export const predict = (shipmentId) => client.post("/predict", { shipment_id: shipmentId }).then((r) => r.data);
export const getAlerts = (params = {}) => client.get("/alerts", { params }).then((r) => r.data);
export const getDecisions = (id) => client.get(`/decisions/${id}`).then((r) => r.data);
export const getRoutes = (id) => client.get(`/routes/${id}`).then((r) => r.data);
export const getWarehouses = () => client.get("/warehouses").then((r) => r.data);
export const getModelMetrics = () => client.get("/model-metrics").then((r) => r.data);
export const getGraphNodes = () => client.get("/graph/nodes").then((r) => r.data);

export default client;
