// @vitest-environment jsdom
/**
 * A quit while an answer is being written: the backend ends the turn on `done`
 * and the page reads its rows again from a backend that is stopping. That read
 * fails for a reason the user asked for, so it leaves no ERROR record. The
 * real API client and logger run here; only `fetch` is replaced.
 */
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act } from "@testing-library/react";

vi.mock("react-router-dom", () => ({
  useParams: () => ({ id: "7" }),
  useNavigate: () => () => {},
  useLocation: () => ({ pathname: "/conversation/7", state: null }),
}));
vi.mock("../components/Sidebar", () => ({ default: () => null }));
vi.mock("../components/ChatCollapsibleSection", () => ({ default: () => null }));
vi.mock("../components/ConversationHeader", () => ({ default: () => null }));
vi.mock("../components/TypingIndicator", () => ({ default: () => null }));
vi.mock("../components/MarkdownRenderer", () => ({
  default: ({ content }) => <div>{content}</div>,
}));
vi.mock("../components/QuestionInput", () => ({
  default: ({ onSend }) => <button onClick={() => onSend("hi", [], [])}>SEND</button>,
}));

import ConversationPage from "./ConversationPage.jsx";
import { resetTurnStore } from "../shared/turns/turnStore";
import { markBackendStopping, resetBackendStopping } from "../utils/backendStopping";

const detail = {
  id: 7,
  name: "Kept",
  messages: [],
  llm_id: 1,
  temperature: 0.7,
  top_p: 0.9,
  max_tokens: 512,
  custom_prompt: "",
};

const json = (body) => ({ ok: true, status: 200, json: async () => body });
const encoder = new TextEncoder();

let sendSpy;
let backendGone;
let endStream;

/** An answer whose stream ends on `done` once the test calls `endStream`. */
const heldAnswer = () => {
  const ended = new Promise((resolve) => {
    endStream = resolve;
  });
  let reads = 0;
  return {
    ok: true,
    status: 200,
    body: {
      getReader: () => ({
        read: async () => {
          reads += 1;
          if (reads === 1) {
            return { done: false, value: encoder.encode('{"t":"answer","text":"Partial."}\n') };
          }
          if (reads === 2) {
            await ended;
            return { done: false, value: encoder.encode('{"t":"done"}\n') };
          }
          return { done: true, value: undefined };
        },
      }),
    },
  };
};

beforeEach(() => {
  resetTurnStore();
  resetBackendStopping();
  Element.prototype.scrollTo = () => {};
  backendGone = false;
  endStream = null;
  sendSpy = vi.fn();
  window.logAPI = { send: sendSpy };
  vi.spyOn(console, "warn").mockImplementation(() => {});
  vi.spyOn(console, "error").mockImplementation(() => {});
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url) => {
      if (backendGone) throw new TypeError("Failed to fetch");
      const u = String(url);
      if (u.includes("/query")) return heldAnswer();
      if (u.endsWith("/conversations/7")) return json(detail);
      return json([]);
    })
  );
});

afterEach(() => {
  cleanup();
  resetBackendStopping();
  delete window.logAPI;
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const entries = () => sendSpy.mock.calls.map(([entry]) => entry);
const pageRead = () =>
  entries().find((e) => e.msg === "Failed to fetch messages and conversations");

/** Send, then lose the backend while the answer is being written. */
const loseBackendMidAnswer = async (announce) => {
  render(<ConversationPage />);
  await act(async () => {});
  fireEvent.click(await screen.findByText("SEND"));
  await screen.findByText("Partial.");
  announce();
  backendGone = true;
  await act(async () => endStream());
  await waitFor(() => expect(pageRead()).toBeTruthy());
};

describe("an answer the stopping backend ends", () => {
  it("leaves no ERROR or WARN record when the app is quitting", async () => {
    await loseBackendMidAnswer(markBackendStopping);

    expect(entries().filter((e) => e.level === "error" || e.level === "warn")).toEqual([]);
    expect(pageRead().level).toBe("info");
  });

  it("writes the failed read at error while the app is running", async () => {
    await loseBackendMidAnswer(() => {});

    expect(pageRead().level).toBe("error");
    expect(entries().some((e) => e.msg === "api.failure" && e.level === "error")).toBe(true);
  });
});
