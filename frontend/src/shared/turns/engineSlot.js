// The renderer's view of who answers when. This computer's engine answers one
// request at a time (the backend's generation lock is the real serializer);
// this mutex makes that order visible and honest in the interface. Requests
// carry a scope naming their holder — "chat" for the conversations' turn
// store, "arena" for the Arena's (shared/turns/arenaStore.js) — and the slot
// is granted strictly by arrival time across scopes, so the waiting statuses
// never lie about who answers next.
//
// A conversation on a cloud model (#901) takes nothing of the engine: it waits
// for its own answers only, in a lane of its own (`runsInCloud`).

import { runsInCloud } from "./cloudConversations";

const ENGINE = "engine";

// Lane -> { waiters: [{ scope, key, grant }] in arrival order, current: the
// request holding the slot, or null }.
const lanes = new Map();
const listeners = new Set();

const laneFor = (key) => (runsInCloud(key) ? `cloud:${key}` : ENGINE);

const notify = () => {
  listeners.forEach((listener) => listener());
};

const pump = (name) => {
  const lane = lanes.get(name);
  if (lane.current !== null) {
    return;
  }
  if (lane.waiters.length === 0) {
    lanes.delete(name);
    return;
  }
  lane.current = lane.waiters.shift();
  notify();
  lane.current.grant();
};

/**
 * Asks for the slot. Resolves with the `release` function once granted — in
 * arrival order across scopes. `release` is idempotent per hold: a turn whose
 * abort and stream end both resolve releases once.
 */
export function requestSlot(scope, key) {
  const name = laneFor(key);
  if (!lanes.has(name)) {
    lanes.set(name, { waiters: [], current: null });
  }
  const lane = lanes.get(name);
  return new Promise((resolve) => {
    const waiter = { scope, key: String(key) };
    let released = false;
    waiter.grant = () =>
      resolve(() => {
        if (released) {
          return;
        }
        released = true;
        if (lane.current === waiter) {
          lane.current = null;
          notify();
          if (lanes.get(name) === lane) {
            pump(name);
          }
        }
      });
    lane.waiters.push(waiter);
    pump(name);
  });
}

/**
 * Who holds what a turn of the conversation `key` would wait for (the engine
 * without a `key`): `{ scope, key }` ("chat" and the conversation id, or
 * "arena"), or null when it is free. What a message queued behind it is
 * told it waits for.
 */
export function getSlotHolder(key = null) {
  const current = lanes.get(key === null ? ENGINE : laneFor(key))?.current ?? null;
  return current === null ? null : { scope: current.scope, key: current.key };
}

/** Whether any turn holds this computer's engine. */
export function isEngineBusy() {
  return getSlotHolder() !== null;
}

/** useSyncExternalStore's contract: notified on every grant and release. */
export function subscribeEngineSlot(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** Test helper: forget the holds and every waiter. */
export function resetEngineSlot() {
  lanes.clear();
  notify();
}
