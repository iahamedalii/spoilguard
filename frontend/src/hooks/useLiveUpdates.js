import { useEffect, useState, useCallback } from "react";
import { getSocket } from "../services/socket";

/**
 * Subscribes to the live update channel (sensor_reading, prediction,
 * prediction_skipped, shipment_created events) and keeps a rolling log.
 * This is the hook that makes the dashboard "live" instead of polling.
 */
export function useLiveUpdates() {
  const [events, setEvents] = useState([]);

  const handleEvent = useCallback((type) => (data) => {
    setEvents((prev) => [{ type, data, ts: Date.now() }, ...prev].slice(0, 100));
  }, []);

  useEffect(() => {
    const socket = getSocket();
    const onReading = handleEvent("sensor_reading");
    const onPrediction = handleEvent("prediction");
    const onSkipped = handleEvent("prediction_skipped");
    const onCreated = handleEvent("shipment_created");

    socket.on("sensor_reading", onReading);
    socket.on("prediction", onPrediction);
    socket.on("prediction_skipped", onSkipped);
    socket.on("shipment_created", onCreated);

    return () => {
      socket.off("sensor_reading", onReading);
      socket.off("prediction", onPrediction);
      socket.off("prediction_skipped", onSkipped);
      socket.off("shipment_created", onCreated);
    };
  }, [handleEvent]);

  return events;
}
