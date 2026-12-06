// The renderer's view of the single generation slot. One model answers one
// request at a time (the backend's generation lock is the real serializer);
// this mutex makes that order visible and honest in the interface. Requests
// carry a scope naming their holder — "chat" for the conversations' turn
// store, the only holder today; "arena" is reserved for the Arena's store —
// and the slot is granted strictly by arrival time across scopes, so the
// waiting statuses never lie about who answers next.

// Requests waiting for the slot, in arrival order: { scope, key, grant }.
const waiters = [];
// The request holding the slot, or null.
let current = null;
const listeners = new Set();

const notify = () => {
  listeners.forEach((listener) => listener());
};

const pump = () => {
  if (current !== null || waiters.length === 0) {
    return;
  }
  current = waiters.shift();
  notify();
  current.grant();
};

/**
 * Asks for the slot. Resolves with the `release` function once granted — in
 * arrival order across scopes. `release` is idempotent per hold: a turn whose
 * abort and stream end both resolve releases once.
 */
export function requestSlot(scope, key) {
  return new Promise((resolve) => {
    const waiter = { scope, key: String(key) };
    let released = false;
    waiter.grant = () =>
      resolve(() => {
        if (released) {
          return;
        }
        released = true;
        if (current === waiter) {
          current = null;
          notify();
          pump();
        }
      });
    waiters.push(waiter);
    pump();
  });
}

/**
 * Who holds the slot: `{ scope, key }` ("chat" and the conversation id, or
 * "arena"), or null when it is free. What a message queued behind it is
 * told it waits for.
 */
export function getSlotHolder() {
  return current === null ? null : { scope: current.scope, key: current.key };
}

/** Whether any turn holds the slot. */
export function isEngineBusy() {
  return current !== null;
}

/** useSyncExternalStore's contract: notified on every grant and release. */
export function subscribeEngineSlot(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** Test helper: forget the hold and every waiter. */
export function resetEngineSlot() {
  waiters.length = 0;
  if (current !== null) {
    current = null;
  }
  notify();
}
