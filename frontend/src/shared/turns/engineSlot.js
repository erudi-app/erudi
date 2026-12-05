// The renderer's view of the single generation slot. One model answers one
// request at a time (the backend's generation lock is the real serializer);
// this mutex makes that order visible and honest in the interface. It carries
// two scopes — "chat" and "arena" — whose queues are isolated in content and
// UI but share the slot, granted strictly by arrival time across both: a chat
// message sent after an Arena run would otherwise race it on the backend lock
// and the waiting status would lie.

// Requests waiting for the slot, in arrival order: { scope, key, grant }.
const waiters = [];
// The request holding the slot, or null.
let current = null;
const listeners = new Set();
let version = 0;

const notify = () => {
  version += 1;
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

/** What holds the slot now: `{ scope, key }`, or null. */
export function slotHolder() {
  return current ? { scope: current.scope, key: current.key } : null;
}

/** Whether any turn holds the slot (chat or Arena). */
export function isEngineBusy() {
  return current !== null;
}

/** useSyncExternalStore's contract: `subscribe` + a version snapshot. */
export function subscribeEngineSlot(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function engineSlotVersion() {
  return version;
}

/** Test helper: forget the hold and every waiter. */
export function resetEngineSlot() {
  waiters.length = 0;
  if (current !== null) {
    current = null;
  }
  notify();
}
