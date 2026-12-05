// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act } from "@testing-library/react";

// De-greying (#604): nothing app-wide is disabled by a turn. While an answer
// is being written, the sidebar, the history list, export and the composer
// stay usable; in the conversation being answered only the model picker,
// Save as defaults, /model, /context and /compact stay unavailable — in the
// header AND in the composer (the old gate held only before the first stream
// event, and never in the composer). A turn in ANOTHER conversation disables
// nothing here.

const { tracedFetchMock, navigateMock, paramsMock, sidebarProps, historyProps } = vi.hoisted(
  () => ({
    tracedFetchMock: vi.fn(),
    navigateMock: vi.fn(),
    paramsMock: { id: "7" },
    sidebarProps: [],
    historyProps: [],
  })
);

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn(async () => []), patch: vi.fn(), put: vi.fn() },
  tracedFetch: tracedFetchMock,
}));

vi.mock("react-router-dom", () => ({
  useParams: () => paramsMock,
  useNavigate: () => navigateMock,
}));

// The nav rail and the history section record the props the page hands them:
// the de-grey is that no turn ever disables them.
vi.mock("../components/Sidebar", () => ({
  default: (props) => {
    sidebarProps.push(props);
    return null;
  },
}));
vi.mock("../components/ChatCollapsibleSection", () => ({
  default: (props) => {
    historyProps.push(props);
    return null;
  },
}));
vi.mock("../components/TypingIndicator", () => ({ default: () => null }));
vi.mock("../components/MarkdownRenderer", () => ({
  default: ({ content }) => <div data-testid="answer">{content}</div>,
}));

import ConversationPage from "./ConversationPage.jsx";
import apiClient from "../services/api/client";
import { resetTurnStore, send as sendTurn } from "../shared/turns/turnStore";

const MODELS = [{ id: 1, name: "Qwen3-4B", supports_tools: true, supports_tools_wire: true }];
const DETAILS = {
  7: { id: 7, name: "A conversation", llm_id: 1, temperature: 0.7, top_p: 0.9, custom_prompt: "" },
  8: { id: 8, name: "B conversation", llm_id: 1, temperature: 0.7, top_p: 0.9, custom_prompt: "" },
};
const ROWS = {
  7: [{ id: 1, sender: "user", content: "earlier in A" }],
  8: [{ id: 2, sender: "user", content: "earlier in B" }],
};

const encoder = new TextEncoder();
function controlledStream() {
  const queue = [];
  let waiting = null;
  let ended = false;
  const deliver = (chunk) => {
    if (waiting) {
      const resolve = waiting;
      waiting = null;
      resolve(chunk);
    } else {
      queue.push(chunk);
    }
  };
  return {
    response: {
      ok: true,
      body: {
        getReader: () => ({
          read: () =>
            new Promise((resolve) => {
              if (queue.length) resolve(queue.shift());
              else if (ended) resolve({ done: true, value: undefined });
              else waiting = resolve;
            }),
        }),
      },
    },
    push: (line) => deliver({ done: false, value: encoder.encode(line + "\n") }),
    end: () => {
      ended = true;
      deliver({ done: true, value: undefined });
    },
  };
}

let queryStream;
const routeFetch = async (url) => {
  const u = String(url);
  const match = u.match(/\/conversations\/(\d+)(\/\w+)?/);
  if (match?.[2] === "/query") return queryStream.response;
  if (match?.[2] === "/fetch_messages") return { ok: true, json: async () => ROWS[match[1]] };
  if (u.endsWith("/llms/local")) return { ok: true, json: async () => MODELS };
  if (match && !match[2]) return { ok: true, json: async () => DETAILS[match[1]] };
  return { ok: true, json: async () => [] };
};

const composer = () => document.querySelector("textarea");
const typeAndEnter = (value) => {
  fireEvent.change(composer(), { target: { value } });
  fireEvent.keyDown(composer(), { key: "Enter" });
};
const openSettings = () =>
  fireEvent.click(screen.getByRole("button", { name: "Conversation settings" }));
const pickerButton = () => screen.getByRole("button", { name: /Qwen3-4B/ });

const renderAndSettle = async () => {
  const view = render(<ConversationPage />);
  await waitFor(() => expect(composer()).toBeTruthy());
  await waitFor(() => expect(composer().disabled).toBe(false));
  return view;
};

// This conversation's answer runs: send, with no stream event yet (`waiting`)
// or after the first text (`streaming`).
const startTurnHere = async ({ streaming = false } = {}) => {
  typeAndEnter("A long answer please");
  await waitFor(() => expect(pickerButton().disabled).toBe(true));
  if (streaming) {
    await act(async () => {
      queryStream.push('{"t":"answer","text":"Long"}');
    });
    await screen.findByText("Long");
  }
};

beforeEach(() => {
  Element.prototype.scrollTo = () => {};
  resetTurnStore();
  paramsMock.id = "7";
  sidebarProps.length = 0;
  historyProps.length = 0;
  queryStream = controlledStream();
  tracedFetchMock.mockReset();
  tracedFetchMock.mockImplementation(routeFetch);
  apiClient.get.mockReset();
  apiClient.get.mockImplementation(async (path) => {
    const match = String(path).match(/\/conversations\/(\d+)\/fetch_messages/);
    return match ? ROWS[match[1]] : [];
  });
});
afterEach(cleanup);

describe("de-greying (#604)", () => {
  it.each([["waiting"], ["streaming"]])(
    "keeps the sidebar, the history, export and the composer usable while %s",
    async (phase) => {
      await renderAndSettle();
      await startTurnHere({ streaming: phase === "streaming" });

      // Nothing app-wide is disabled by a turn.
      expect(sidebarProps.at(-1).disabled).toBeFalsy();
      expect(historyProps.at(-1).disabled).toBeFalsy();
      expect(composer().disabled).toBe(false);
      openSettings();
      expect(screen.getByRole("button", { name: "Export as Markdown" }).disabled).toBe(false);
      queryStream.end();
    }
  );

  it("gates /model, /context and /compact in the header for the WHOLE turn, streaming included", async () => {
    await renderAndSettle();
    // Red before this change: the gate only held while `loading`, which ended
    // at the first stream event.
    await startTurnHere({ streaming: true });
    openSettings();
    expect(screen.getByRole("button", { name: /^Model/ }).disabled).toBe(true);
    expect(screen.getByRole("button", { name: /^Context/ }).disabled).toBe(true);
    expect(screen.getByRole("button", { name: /^Compact/ }).disabled).toBe(true);
    expect(screen.getByRole("button", { name: /^Config/ }).disabled).toBe(false);
    expect(pickerButton().disabled).toBe(true);

    await act(async () => {
      queryStream.push('{"t":"done"}');
      queryStream.end();
    });
    await waitFor(() =>
      expect(screen.getByRole("button", { name: /^Model/ }).disabled).toBe(false)
    );
    expect(pickerButton().disabled).toBe(false);
  });

  it("gates the same commands in the composer: typed in full they run nothing and say to wait", async () => {
    await renderAndSettle();
    await startTurnHere({ streaming: true });

    // Red before this change: the composer never applied the gate.
    typeAndEnter("/model");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(await screen.findByText("Wait for the answer to end to use /model.")).toBeTruthy();
    typeAndEnter("/context");
    expect(await screen.findByText("Wait for the answer to end to use /context.")).toBeTruthy();
    expect(apiClient.get).not.toHaveBeenCalledWith("/conversations/7/context");
    // The drop-up no longer offers them while the answer is written.
    fireEvent.change(composer(), { target: { value: "/" } });
    const menu = screen.getByRole("listbox");
    expect(menu.textContent).toContain("/config");
    expect(menu.textContent).not.toContain("/model");
    expect(menu.textContent).not.toContain("/context");
    expect(menu.textContent).not.toContain("/compact");
    fireEvent.change(composer(), { target: { value: "" } });
    queryStream.end();
  });

  it("disables nothing here while only ANOTHER conversation answers", async () => {
    await renderAndSettle();
    // Conversation 8 streams through the store; the page shows 7.
    sendTurn("8", { question: "for B" });
    await waitFor(() =>
      expect(tracedFetchMock.mock.calls.some(([u]) => String(u).includes("/8/query"))).toBe(true)
    );

    // This conversation's composer and commands stay usable.
    expect(composer().disabled).toBe(false);
    expect(pickerButton().disabled).toBe(false);
    openSettings();
    expect(screen.getByRole("button", { name: /^Model/ }).disabled).toBe(false);
    expect(screen.getByRole("button", { name: /^Context/ }).disabled).toBe(false);
    fireEvent.change(composer(), { target: { value: "/" } });
    expect(screen.getByRole("listbox").textContent).toContain("/model");
    fireEvent.change(composer(), { target: { value: "" } });
    queryStream.end();
  });
});
