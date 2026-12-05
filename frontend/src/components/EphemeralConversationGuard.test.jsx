// @vitest-environment jsdom
import React, { useEffect } from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, cleanup, act } from "@testing-library/react";
import { MemoryRouter, useNavigate } from "react-router-dom";

// #428: an ephemeral conversation is deleted when the conversation id in the
// route changes, and only then: never on a re-render of the same route.

const { tracedFetchMock } = vi.hoisted(() => ({ tracedFetchMock: vi.fn() }));
vi.mock("../services/api/client", () => ({ tracedFetch: tracedFetchMock }));

import EphemeralConversationGuard from "./EphemeralConversationGuard";
import { markEphemeral, resetEphemeralConversations } from "../utils/ephemeralConversations";
import { configureTurnStore, getSnapshot, send } from "../shared/turns/turnStore";
import { getDraft, resetComposerDrafts, setDraft } from "../shared/composerDrafts";

// Starts a turn for `id` through the turn store, on its own injected fetch so
// the DELETE assertions below see only the guard's requests. Returns the
// /query signal once the stream is open.
async function startStreamingTurn(id) {
  let signal = null;
  configureTurnStore({
    fetcher: async (url, options = {}) => {
      const u = String(url);
      if (u.includes("/query")) {
        signal = options.signal;
        return {
          ok: true,
          body: {
            getReader: () => ({
              read: () =>
                new Promise((_, reject) =>
                  options.signal.addEventListener("abort", () =>
                    reject(Object.assign(new Error("Aborted"), { name: "AbortError" }))
                  )
                ),
            }),
          },
        };
      }
      if (u.includes("fetch_messages")) {
        return { ok: true, json: async () => [{ id: 1, sender: "user", content: "earlier" }] };
      }
      return { ok: true, json: async () => ({ id, name: "Named chat" }) };
    },
  });
  send(String(id), { question: "hi" });
  await act(async () => {
    while (getSnapshot(String(id)).live === null) {
      await new Promise((resolve) => setTimeout(resolve, 5));
    }
    while (signal === null) {
      await new Promise((resolve) => setTimeout(resolve, 5));
    }
  });
  return () => signal;
}

let navigate;
const keepNavigate = (fn) => {
  navigate = fn;
};
// Hands the router's navigate to the test.
function NavigateHandle() {
  const routerNavigate = useNavigate();
  useEffect(() => keepNavigate(routerNavigate), [routerNavigate]);
  return null;
}

const renderAt = (path) =>
  render(
    <MemoryRouter initialEntries={[path]}>
      <EphemeralConversationGuard />
      <NavigateHandle />
    </MemoryRouter>
  );

const deletes = () =>
  tracedFetchMock.mock.calls.filter(([, options]) => options?.method === "DELETE");

beforeEach(() => {
  resetEphemeralConversations();
  resetComposerDrafts();
  tracedFetchMock.mockReset();
  tracedFetchMock.mockResolvedValue({ ok: true, status: 200 });
});
afterEach(cleanup);

describe("EphemeralConversationGuard", () => {
  it("deletes an ephemeral conversation when another conversation opens", async () => {
    markEphemeral(5);
    renderAt("/erudi/conversations/5");

    await act(async () => navigate("/erudi/conversations/6"));

    expect(deletes()).toHaveLength(1);
    expect(String(deletes()[0][0])).toMatch(/\/conversations\/5$/);
  });

  it("drops the draft of the ephemeral conversation it leaves, and keeps a regular one's", async () => {
    const empty = { images: [], imagePaths: [], attachments: [] };
    setDraft("5", { ...empty, text: "unsent in 5" });
    setDraft("6", { ...empty, text: "unsent in 6" });
    markEphemeral(5);
    renderAt("/erudi/conversations/5");

    await act(async () => navigate("/erudi/conversations/6"));
    expect(getDraft("5").text).toBe("");

    await act(async () => navigate("/erudi/chat"));
    expect(getDraft("6").text).toBe("unsent in 6");
  });

  it.each([["/erudi/chat"], ["/erudi/settings"]])(
    "deletes it when the user goes to %s",
    async (path) => {
      markEphemeral("5");
      renderAt("/erudi/conversations/5");

      await act(async () => navigate(path));

      expect(deletes()).toHaveLength(1);
    }
  );

  it("does nothing on a re-render or a navigation to the same conversation", async () => {
    markEphemeral(5);
    const view = renderAt("/erudi/conversations/5");

    view.rerender(
      <MemoryRouter initialEntries={["/erudi/conversations/5"]}>
        <EphemeralConversationGuard />
        <NavigateHandle />
      </MemoryRouter>
    );
    await act(async () => navigate("/erudi/conversations/5", { replace: true, state: {} }));

    expect(deletes()).toHaveLength(0);
  });

  it("never deletes a regular conversation", async () => {
    renderAt("/erudi/conversations/5");

    await act(async () => navigate("/erudi/chat"));

    expect(deletes()).toHaveLength(0);
  });

  it("deletes once, however often the route changes afterwards", async () => {
    markEphemeral(5);
    renderAt("/erudi/conversations/5");

    await act(async () => navigate("/erudi/chat"));
    await act(async () => navigate("/erudi/conversations/5"));
    await act(async () => navigate("/erudi/chat"));

    expect(deletes()).toHaveLength(1);
  });

  it("aborts the answer streaming in the conversation before the delete", async () => {
    markEphemeral(5);
    const streamSignal = await startStreamingTurn(5);
    let abortedAtDelete = null;
    tracedFetchMock.mockImplementation(async () => {
      abortedAtDelete = streamSignal().aborted;
      return { ok: true, status: 200 };
    });
    renderAt("/erudi/conversations/5");

    await act(async () => navigate("/erudi/conversations/6"));

    expect(streamSignal().aborted).toBe(true);
    expect(abortedAtDelete).toBe(true);
  });

  it("deletes the open ephemeral conversation, kept alive, when the window closes or reloads", async () => {
    markEphemeral(5);
    const streamSignal = await startStreamingTurn(5);
    renderAt("/erudi/conversations/5");

    await act(async () => {
      window.dispatchEvent(new Event("pagehide"));
    });

    expect(streamSignal().aborted).toBe(true);
    expect(deletes()).toHaveLength(1);
    const [url, options] = deletes()[0];
    expect(String(url)).toMatch(/\/conversations\/5$/);
    expect(options.keepalive).toBe(true);
  });

  it("sends nothing on pagehide for a regular conversation or another page", async () => {
    renderAt("/erudi/conversations/5");
    await act(async () => {
      window.dispatchEvent(new Event("pagehide"));
    });
    markEphemeral(6);
    await act(async () => navigate("/erudi/chat"));
    await act(async () => {
      window.dispatchEvent(new Event("pagehide"));
    });

    expect(deletes()).toHaveLength(0);
  });
});
