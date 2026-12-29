import React, { useState, useEffect, useCallback, useRef, useSyncExternalStore } from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import { CircleQuestionMark, RefreshCw } from "lucide-react";
import Tooltip from "./Tooltip";
import { getApiBaseUrl, sessionHeaders } from "../config/api";
import { isNetworkOnline, subscribeNetworkStatus } from "../utils/networkStatus";
import { createLogger } from "../utils/logger";
import { holdForBackendRestart, resumeAfterBackendRestart } from "../shared/turns/turnStore";

const log = createLogger("ConnectionStatus");

/**
 * Live status pill for the bottom of the sidebar. `compact` (the sidebar
 * folded to its icons) shows the dot alone, its label kept for screen readers
 * and in the tooltip, and the Restart button as an icon.
 *
 * Two signals, neither of which costs a request to anything but the local
 * backend:
 *
 *   - GET /health/ -> {status, db: "ok"|"recovering"|"failed"}
 *       Local and cheap; polled every ~15s on every page, the sidebar being
 *       mounted for as long as the window is open. Drives the backend-reachable check
 *       and surfaces the DB watchdog state added in #162/#270.
 *   - Connectivity, from `navigator.onLine` plus the `online` / `offline`
 *       events, corrected by the requests the app already makes (see
 *       utils/networkStatus). The OS answers instantly and for free; a request
 *       that dies at the network layer overrides it, because a link is not the
 *       same thing as a reachable internet.
 *
 * Display priority (offline is NOT an error -- local chat keeps working):
 *   1. backend unreachable (health poll fails/times out) -> red + Restart
 *   2. db === "recovering"                                -> amber "Restoring the database..."
 *   3. db === "failed"                                    -> red "Database error" + Restart
 *   4. no network                                         -> gray "Offline" (informative)
 *   5. all good                                           -> green "Connected"
 */

// Poll cadence and per-request client timeout for the local health check.
// Exposed as props so tests can drive the state machine on short intervals;
// production uses the defaults.
const HEALTH_POLL_MS = 15000;
const HEALTH_TIMEOUT_MS = 8000;

/**
 * Map the raw signals to a single visual descriptor, honoring the priority
 * order. `state` names the `errors:connection.<state>` subtree (label, title,
 * tooltip) the component translates at render time.
 */
function resolveDisplay({ backendReachable, dbState, online }) {
  if (!backendReachable) {
    return {
      state: "unreachable",
      dot: "bg-red-500",
      labelClass: "text-red-300",
      showRestart: true,
    };
  }
  if (dbState === "recovering") {
    return {
      state: "recovering",
      dot: "bg-amber-400",
      ping: "bg-amber-400/60",
      pulse: true,
      labelClass: "text-amber-300",
    };
  }
  if (dbState === "failed") {
    return {
      state: "databaseError",
      dot: "bg-red-500",
      labelClass: "text-red-300",
      showRestart: true,
    };
  }
  if (online === false) {
    return {
      state: "offline",
      dot: "bg-gray-500",
      labelClass: "text-gray-400",
    };
  }
  return {
    state: "connected",
    dot: "bg-emerald-400",
    ping: "bg-emerald-400/60",
    pulse: true,
    labelClass: "text-gray-300",
  };
}

export default function ConnectionStatus({
  healthPollMs = HEALTH_POLL_MS,
  healthTimeoutMs = HEALTH_TIMEOUT_MS,
  compact = false,
}) {
  const { t } = useTranslation();
  // Optimistic backend defaults so mounting never flashes an alarming state
  // before the first health poll resolves.
  const [health, setHealth] = useState({
    backendReachable: true,
    dbState: "ok",
  });
  // Whether a health poll has answered yet (success or failure): until then
  // the pill shows its optimistic default, not a reading. Exposed as
  // `data-checked` for the end-to-end suite.
  const [checked, setChecked] = useState(false);
  // Connectivity needs no such guess: the operating system already knows the
  // answer. No request of our own, ever: the OS reports link changes as they
  // happen and the API client reports requests that died on the wire.
  const online = useSyncExternalStore(subscribeNetworkStatus, isNetworkOnline);
  const status = { ...health, online };

  // Kept in a ref so the interval callback always sees the latest timeout
  // without re-subscribing the effect on every prop identity change.
  const healthTimeoutRef = useRef(healthTimeoutMs);
  useEffect(() => {
    healthTimeoutRef.current = healthTimeoutMs;
  });

  useEffect(() => {
    let cancelled = false;
    const controllers = new Set();
    // Guards against overlapping requests (a slow poll must not stack on top of
    // the next interval tick).
    let inFlight = false;

    async function pollHealth() {
      if (cancelled || inFlight) return;
      inFlight = true;
      const controller = new AbortController();
      controllers.add(controller);
      const timer = setTimeout(() => controller.abort(), healthTimeoutRef.current);
      try {
        // A raw fetch, not the API client: a poll is no user action and must
        // not log or retry. It carries the session token all the same (#89).
        const res = await fetch(`${getApiBaseUrl()}/health/`, {
          signal: controller.signal,
          cache: "no-store",
          headers: await sessionHeaders(),
        });
        if (!res.ok) throw new Error(`health ${res.status}`);
        const data = await res.json();
        if (cancelled) return;
        const db = data && typeof data.db === "string" ? data.db : "ok";
        setHealth((s) => ({ ...s, backendReachable: true, dbState: db }));
        setChecked(true);
      } catch {
        // Any failure/timeout means the local backend is not answering. A failed
        // poll is a state change, never a crash.
        if (!cancelled) {
          setHealth((s) => ({ ...s, backendReachable: false }));
          setChecked(true);
        }
      } finally {
        clearTimeout(timer);
        controllers.delete(controller);
        inFlight = false;
      }
    }

    pollHealth();
    const healthTimer = setInterval(pollHealth, healthPollMs);

    return () => {
      cancelled = true;
      clearInterval(healthTimer);
      controllers.forEach((c) => c.abort());
    };
  }, [healthPollMs]);

  const handleRestart = useCallback(() => {
    // The conversations' queue holds through the restart: nothing is sent to
    // a backend that is not there, and App.jsx resumes it on `ready`.
    holdForBackendRestart();
    const pending = window.backendAPI?.restartBackend?.();
    if (pending && typeof pending.catch === "function") {
      pending.catch((error) => {
        log.error("The backend restart the user asked for did not happen", error);
        resumeAfterBackendRestart();
      });
    } else {
      resumeAfterBackendRestart();
    }
  }, []);

  const d = resolveDisplay(status);

  return (
    <div
      data-testid="connection-status"
      data-state={d.state}
      data-checked={checked ? "true" : undefined}
      className={
        compact ? "flex flex-col items-center gap-2 py-3" : "flex items-center gap-2.5 px-4 py-3"
      }
      title={t(`errors:connection.${d.state}.title`)}
    >
      <span className="relative flex w-2.5 h-2.5">
        {d.pulse && (
          <span
            className={`absolute inline-flex w-full h-full rounded-full ${d.ping} animate-ping`}
          />
        )}
        <span className={`relative inline-flex w-2.5 h-2.5 rounded-full ${d.dot}`} />
      </span>
      <span className={compact ? "sr-only" : `text-sm ${d.labelClass}`}>
        {t(`errors:connection.${d.state}.label`)}
      </span>
      {d.showRestart && (
        <button
          type="button"
          onClick={handleRestart}
          title={t("errors:connection.restartTitle")}
          aria-label={compact ? t("errors:connection.restart") : undefined}
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-xs text-gray-300 hover:text-white hover:bg-white/10 transition-colors"
        >
          <RefreshCw className="w-3 h-3" />
          {!compact && t("errors:connection.restart")}
        </button>
      )}
      {!compact && (
        <Tooltip side="top-right" width="w-64" content={t(`errors:connection.${d.state}.tooltip`)}>
          <CircleQuestionMark className="w-3.5 h-3.5 text-gray-400 hover:text-emerald-400 transition-colors cursor-help" />
        </Tooltip>
      )}
    </div>
  );
}

ConnectionStatus.propTypes = {
  healthPollMs: PropTypes.number,
  healthTimeoutMs: PropTypes.number,
  compact: PropTypes.bool,
};
