import { useEffect, useRef } from "react";

/**
 * Calls `reload` when the backend has applied a newer model catalog
 * (`catalog_updated`, `backend/src/database/catalog_refresh.py`, through
 * `window.backendAPI.onBackendEvent`, absent outside Electron).
 *
 * Never under the user's eyes: in the window they are using, the cards would
 * change place as they reach for one. The reload then waits for them to look
 * at another window. A page opened later reads the new catalog anyway.
 */
export function useCatalogUpdate(reload) {
  const reloadRef = useRef(reload);
  useEffect(() => {
    reloadRef.current = reload;
  }, [reload]);

  useEffect(() => {
    const subscribe = window.backendAPI?.onBackendEvent;
    if (typeof subscribe !== "function") return undefined;
    let waiting = false;
    const onBlur = () => {
      if (!waiting) return;
      waiting = false;
      reloadRef.current();
    };
    const unsubscribe = subscribe((evt) => {
      if (evt?.event !== "catalog_updated") return;
      if (document.hasFocus()) waiting = true;
      else reloadRef.current();
    });
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("blur", onBlur);
      if (typeof unsubscribe === "function") unsubscribe();
    };
  }, []);
}
