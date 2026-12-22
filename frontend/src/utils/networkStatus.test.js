// @vitest-environment jsdom
/**
 * Connectivity as the app knows it, without asking anyone.
 *
 * The status pill used to learn whether the machine was online by having the
 * backend send an empty request to a third party every 45 seconds. That handed
 * a stranger a per-machine record of when Erudi runs, so the signal now comes
 * from the operating system's own link state plus the requests the app already
 * makes. The failure modes pinned here: a link that drops must show up at once
 * rather than up to a poll later, and a request that dies at the network layer
 * must be believed even while the OS still claims a link.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import {
  isNetworkOnline,
  reportNetworkFailure,
  reportNetworkSuccess,
  subscribeNetworkStatus,
} from "./networkStatus";

// The OS link and a failed request driving the pill, both ways, are pinned
// through the component that reads them: ConnectionStatus.test.jsx
// ("ConnectionStatus connectivity signal") and client.connectivity.test.js.

/** Set navigator.onLine and fire the matching window event, as a browser does. */
function setLink(up) {
  Object.defineProperty(window.navigator, "onLine", { value: up, configurable: true });
  window.dispatchEvent(new window.Event(up ? "online" : "offline"));
}

beforeEach(() => {
  setLink(true);
  reportNetworkSuccess();
});

afterEach(() => {
  setLink(true);
  reportNetworkSuccess();
});

describe("networkStatus", () => {
  it("clears a past request failure when the link comes back", () => {
    reportNetworkFailure();
    setLink(false);
    setLink(true);

    expect(isNetworkOnline()).toBe(true);
  });

  it("stops calling a listener that unsubscribed", () => {
    const listener = vi.fn();
    subscribeNetworkStatus(listener)();

    setLink(false);

    expect(listener).not.toHaveBeenCalled();
  });
});
