import { useEffect, useState } from "react";
import { MapContainer, TileLayer, Marker, Popup } from "react-leaflet";
import { getWarehouses } from "../services/api";
import "leaflet/dist/leaflet.css";

export default function FleetMap() {
  const [warehouses, setWarehouses] = useState([]);

  useEffect(() => {
    getWarehouses().then(setWarehouses).catch(() => {});
  }, []);

  const center = warehouses.length
    ? [warehouses[0].latitude, warehouses[0].longitude]
    : [16, 77.5]; // fallback center of the transport graph's bounding box

  return (
    <div>
      <h1 style={{ marginBottom: "0.3rem" }}>Live Fleet Map</h1>
      <p style={{ color: "#64748b", marginBottom: "1.5rem" }}>Real warehouse coordinates from the transport graph (Milestone 8)</p>
      <div style={{ borderRadius: 10, overflow: "hidden", boxShadow: "0 1px 3px rgba(0,0,0,0.1)", height: 500 }}>
        <MapContainer center={center} zoom={7} style={{ height: "100%", width: "100%" }}>
          <TileLayer
            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
            attribution='&copy; OpenStreetMap contributors'
          />
          {warehouses.map((w) => (
            <Marker key={w.warehouse_id} position={[w.latitude, w.longitude]}>
              <Popup>
                <b>{w.name}</b><br />
                Capacity: {w.storage_capacity}<br />
                {w.is_available ? "Available" : "Unavailable"}
              </Popup>
            </Marker>
          ))}
        </MapContainer>
      </div>
    </div>
  );
}
