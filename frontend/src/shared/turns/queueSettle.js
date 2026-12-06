// The queued messages a previous page left behind (the window reloaded, the
// app quit or was killed) are put back in their conversations as plain sent
// messages by the backend's settle (`POST /conversations/queue/settle`, see
// docs/guides/conversations.md, "Queued messages"). The queue they belonged to
// went with that page: this page starts with an empty one. The renderer asks
// for the settle once per page load, before anything reads a conversation
// (App.jsx holds the routes until it answers) and before the turn store sends
// anything (its dispatch waits on `whenQueueSettled`). The backend never
// settles on its own, so a backend restarted while the window stays open
// leaves this page's queue alone.
import { tracedFetch } from "../../services/api/client";
import { API_BASE_URL } from "../../config/api.js";
import { createLogger } from "../../utils/logger";

const log = createLogger("queueSettle");

// The page load's settle: started once, never again.
let settling = null;
let settled = false;

async function runSettle() {
  try {
    const res = await tracedFetch(`${API_BASE_URL}/conversations/queue/settle`, {
      method: "POST",
    });
    if (!res.ok) {
      // Degraded: the leftovers stay queued for the next page load, and a
      // message sent now lands before them.
      log.warn(
        `Queued messages left by the previous session were not put back (HTTP ${res.status})`
      );
      return;
    }
    const body = await res.json().catch(() => ({}));
    const failed = Array.isArray(body?.failed) ? body.failed : [];
    const dumped = body?.dumped && typeof body.dumped === "object" ? body.dumped : {};
    const count = Object.values(dumped).reduce((sum, n) => sum + (Number(n) || 0), 0);
    if (failed.length > 0) {
      log.warn(
        `Queued messages of conversation(s) ${failed.join(", ")} were not put back; ` +
          `they stay queued for the next start`
      );
    }
    if (count > 0) {
      log.info(
        `Queued messages put back: ${count} in ${Object.keys(dumped).length} conversation(s)`
      );
    }
  } catch (error) {
    log.warn("Queued messages left by the previous session were not put back", error);
  } finally {
    settled = true;
  }
}

/**
 * Puts back the queued messages a previous page left behind. Once per page
 * load: later calls return the same promise. Never rejects — a failure is
 * logged and the app goes on.
 */
export function settleQueuedMessages() {
  if (!settling) {
    settling = runSettle();
  }
  return settling;
}

/** The settle in flight, or null when none was asked or it has answered. */
export function whenQueueSettled() {
  return settling && !settled ? settling : null;
}

/** Test helper: forget the page load's settle. */
export function resetQueueSettle() {
  settling = null;
  settled = false;
}
