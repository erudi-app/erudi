import { useEffect, useState } from "react";

/**
 * How many times the main process has reported the backend ready and healthy
 * since the component mounted (`backend_ready`, main.js; through
 * `window.backendAPI.onBackendEvent`, absent outside Electron, where it stays
 * 0). A backend restarted under an open window (the inference-engine switch, a
 * Retry) is gone for a while: a screen that read it meanwhile reads it again
 * when this count changes (#817).
 *
 * App.jsx subscribed to the same events first (it mounts before any page), so
 * by the time this listener runs the API client already points at the
 * restarted backend's port.
 */
export function useBackendReadyCount() {
  const [count, setCount] = useState(0);

  useEffect(() => {
    const subscribe = window.backendAPI?.onBackendEvent;
    if (typeof subscribe !== "function") return undefined;
    const unsubscribe = subscribe((evt) => {
      if (evt?.event === "backend_ready") setCount((n) => n + 1);
    });
    return () => {
      if (typeof unsubscribe === "function") unsubscribe();
    };
  }, []);

  return count;
}
