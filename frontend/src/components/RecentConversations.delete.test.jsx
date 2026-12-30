// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor } from "@testing-library/react";

// #228 — deleting a conversation must fire exactly ONE DELETE request.
// Ownership contract: THIS child owns the mutation. It issues the single DELETE,
// then calls onDelete for post-delete UI only. This test pins the child side of
// the contract (one DELETE + one onDelete per confirmed delete) so a parent's
// onDelete can never re-introduce the original double-fire.

const { tracedFetchMock, navigateMock } = vi.hoisted(() => ({
  tracedFetchMock: vi.fn(),
  navigateMock: vi.fn(),
}));

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn(async () => []) },
  apiClient: { get: vi.fn(async () => []) },
  tracedFetch: tracedFetchMock,
}));

vi.mock("react-router-dom", () => ({
  // A row opens its conversation through a link.
  Link: ({ to, children, ...rest }) => (
    <a href={to} {...rest}>
      {children}
    </a>
  ),
  useNavigate: () => navigateMock,
}));

import RecentConversations from "./RecentConversations.jsx";
import { getSnapshot, resetTurnStore, send } from "../shared/turns/turnStore";
import { getDraft, resetComposerDrafts, setDraft } from "../shared/composerDrafts";

const items = [{ id: "7", name: "My chat" }];

const deleteCalls = () =>
  tracedFetchMock.mock.calls.filter(([, opts]) => opts?.method === "DELETE");

beforeEach(() => {
  resetTurnStore();
  resetComposerDrafts();
  tracedFetchMock.mockReset();
  tracedFetchMock.mockImplementation(async () => ({ ok: true }));
});
afterEach(() => {
  cleanup();
});

describe("a conversation that works in a folder (#541)", () => {
  const folder = { path: "/Users/u/Factures 2026", name: "Factures 2026" };

  it("shows its folder in the list, and says the delete leaves the folder", () => {
    render(<RecentConversations items={[...items, { id: "8", name: "Doublons", folder }]} />);
    const [free, inFolder] = screen.getAllByTestId("conversation-row-name");
    expect(free.textContent).toBe("My chat");
    expect(free.querySelector("svg")).toBeNull();
    expect(inFolder.textContent).toBe("Doublons · Factures 2026");
    expect(inFolder.querySelector("svg")).not.toBeNull();

    const remove = screen.getAllByRole("button", { name: "Delete conversation" });
    fireEvent.click(remove[1]);
    expect(screen.getByTestId("delete-keeps-folder").textContent).toContain("Factures 2026");
    fireEvent.click(screen.getByText("Cancel"));
    fireEvent.click(remove[0]);
    expect(screen.queryByTestId("delete-keeps-folder")).toBeNull();
  });
});

describe("RecentConversations delete (#228)", () => {
  it("drops the unsent draft of the deleted conversation, only once the delete succeeded", async () => {
    const empty = { images: [], imagePaths: [], attachments: [] };
    setDraft("7", { ...empty, text: "unsent" });
    tracedFetchMock.mockResolvedValue({ ok: false, status: 500, json: async () => ({}) });
    vi.spyOn(window, "alert").mockImplementation(() => {});
    const onDelete = vi.fn();
    render(<RecentConversations items={items} onDelete={onDelete} />);

    fireEvent.click(screen.getByLabelText("Delete conversation"));
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    expect(await screen.findByText(/^Deleting conversation failed: /)).toBeTruthy();
    expect(window.alert).not.toHaveBeenCalled();
    expect(getDraft("7").text).toBe("unsent");

    tracedFetchMock.mockResolvedValue({ ok: true });
    fireEvent.click(screen.getByLabelText("Delete conversation"));
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    await waitFor(() => expect(onDelete).toHaveBeenCalledTimes(1));
    expect(getDraft("7").text).toBe("");
  });

  it("aborts the answer the conversation is streaming, so the delete is not held by it", async () => {
    // The turn store streams an answer for conversation 7; the backend
    // answers the DELETE only once the conversation's turn has ended: here,
    // once the answer's fetch is aborted.
    let streamingSignal = null;
    tracedFetchMock.mockImplementation((url, opts) => {
      const u = String(url);
      if (opts?.method === "DELETE") {
        return new Promise((resolve) => {
          if (streamingSignal?.aborted) return resolve({ ok: true });
          streamingSignal?.addEventListener("abort", () => resolve({ ok: true }));
        });
      }
      if (u.includes("/query")) {
        streamingSignal = opts.signal;
        // A stream that ends only when the turn is aborted.
        return {
          ok: true,
          body: {
            getReader: () => ({
              read: () =>
                new Promise((_, reject) =>
                  opts.signal.addEventListener("abort", () =>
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
      if (u.endsWith("/conversations/7")) {
        return { ok: true, json: async () => ({ id: 7, name: "My chat" }) };
      }
      return { ok: true, json: async () => [] };
    });
    send("7", { question: "hi" });
    await waitFor(() => expect(streamingSignal).not.toBe(null));

    const onDelete = vi.fn();
    render(<RecentConversations items={items} onDelete={onDelete} />);

    fireEvent.click(screen.getByLabelText("Delete conversation"));
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));

    await waitFor(() => expect(onDelete).toHaveBeenCalledWith("7"));
    expect(streamingSignal.aborted).toBe(true);
  });

  it("keeps the queued messages when the DELETE fails: only a successful delete drops them", async () => {
    const streamSignals = [];
    tracedFetchMock.mockImplementation((url, opts) => {
      const u = String(url);
      if (opts?.method === "DELETE") return { ok: false, status: 500, json: async () => ({}) };
      if (u.includes("/query")) {
        streamSignals.push(opts.signal);
        return {
          ok: true,
          body: {
            getReader: () => ({
              read: () =>
                new Promise((_, reject) =>
                  opts.signal.addEventListener("abort", () =>
                    reject(Object.assign(new Error("Aborted"), { name: "AbortError" }))
                  )
                ),
            }),
          },
        };
      }
      if (u.endsWith("/conversations/7")) {
        return {
          ok: true,
          json: async () => ({
            id: 7,
            name: "My chat",
            messages: [{ id: 1, sender: "user", content: "earlier" }],
          }),
        };
      }
      return { ok: true, json: async () => [] };
    });
    send("7", { question: "one" });
    await waitFor(() => expect(streamSignals).toHaveLength(1));
    send("7", { question: "two" });
    expect(getSnapshot("7").queue).toHaveLength(1);

    vi.spyOn(window, "alert").mockImplementation(() => {});
    const onDelete = vi.fn();
    render(<RecentConversations items={items} onDelete={onDelete} />);
    fireEvent.click(screen.getByLabelText("Delete conversation"));
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));

    expect(await screen.findByText(/^Deleting conversation failed: /)).toBeTruthy();
    expect(window.alert).not.toHaveBeenCalled();
    // The live answer was aborted (the backend's delete needed it), but the
    // queued message was not lost: the failed delete dropped nothing, and
    // the held message dispatches once the failure is known.
    expect(streamSignals[0].aborted).toBe(true);
    expect(onDelete).not.toHaveBeenCalled();
    await waitFor(() => expect(getSnapshot("7").live?.user.content).toBe("two"));
  });

  it("fires exactly one DELETE and one onDelete, even when confirmed again while it is on its way", async () => {
    let answer;
    tracedFetchMock.mockImplementation(
      () =>
        new Promise((resolve) => {
          answer = resolve;
        })
    );
    vi.spyOn(window, "alert").mockImplementation(() => {});
    const onDelete = vi.fn();
    render(<RecentConversations items={items} onDelete={onDelete} />);

    // Open the confirm modal, then confirm the delete.
    fireEvent.click(screen.getByLabelText("Delete conversation"));
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    await waitFor(() => expect(deleteCalls()).toHaveLength(1));
    expect(String(deleteCalls()[0][0])).toContain("/conversations/7");
    fireEvent.click(screen.getByLabelText("Delete conversation"));
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));

    expect(deleteCalls()).toHaveLength(1);
    answer({ ok: true });
    await waitFor(() => expect(onDelete).toHaveBeenCalledTimes(1));
    expect(onDelete).toHaveBeenCalledWith("7");
    expect(window.alert).not.toHaveBeenCalled();
  });
});
