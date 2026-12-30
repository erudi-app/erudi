// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act } from "@testing-library/react";

// #90 — the live/persisted reasoning trace panel on the conversation page:
//  - a thinking+tool turn shows the strip live (expanded) then auto-collapses on
//    the first answer event;
//  - a persisted message with a `trace` array replays the collapsed strip;
//  - an `error` event renders the SAME red error bubble the sentinel produces.
// (Line splitting: shared/turns/readNdjson.test.js. The strip itself, its
// empty and truncated states: components/TraceStrip.test.jsx.)

const { tracedFetchMock, navigateMock, locationMock } = vi.hoisted(() => ({
  tracedFetchMock: vi.fn(),
  navigateMock: vi.fn(),
  locationMock: { pathname: "/conversation/7", state: null },
}));

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn(async () => []) },
  apiClient: { get: vi.fn(async () => []) },
  tracedFetch: tracedFetchMock,
}));

vi.mock("react-router-dom", () => ({
  useParams: () => ({ id: "7" }),
  useNavigate: () => navigateMock,
  useLocation: () => locationMock,
}));

// Stub heavy/irrelevant children. MarkdownRenderer echoes content so the answer
// bubble text is assertable. TraceStrip is the real component under test.
vi.mock("../components/ConversationHeader", () => ({ default: () => null }));
vi.mock("../components/TypingIndicator", () => ({ default: () => null }));
vi.mock("../components/MarkdownRenderer", () => ({
  default: ({ content }) => <div data-testid="answer">{content}</div>,
}));
vi.mock("../components/QuestionInput", () => ({
  default: ({ onSend }) => <button onClick={() => onSend("hi", [], [])}>SEND</button>,
}));

import ConversationPage from "./ConversationPage.jsx";
import { resetTurnStore } from "../shared/turns/turnStore";
import apiClient from "../services/api/client";

const conversationDetail = {
  id: 7,
  llm_id: 1,
  temperature: 0.7,
  top_p: 0.9,
  max_tokens: 512,
  custom_prompt: "",
};

/** A streaming Response whose body reader is fed chunks on demand. */
function makeControlledStream() {
  const enc = new TextEncoder();
  const queue = [];
  let waiting = null;
  let ended = false;
  const push = (str) => {
    const chunk = { done: false, value: enc.encode(str) };
    if (waiting) {
      const resolve = waiting;
      waiting = null;
      resolve(chunk);
    } else {
      queue.push(chunk);
    }
  };
  const end = () => {
    ended = true;
    if (waiting) {
      const resolve = waiting;
      waiting = null;
      resolve({ done: true, value: undefined });
    }
  };
  const read = () =>
    new Promise((resolve) => {
      if (queue.length) {
        resolve(queue.shift());
      } else if (ended) {
        resolve({ done: true, value: undefined });
      } else {
        waiting = resolve;
      }
    });
  return { response: { ok: true, body: { getReader: () => ({ read }) } }, push, end };
}

/** An already-finished plain-text stream (used for the title-gen reader). */
const doneStream = () => ({
  ok: true,
  body: { getReader: () => ({ read: async () => ({ done: true, value: undefined }) }) },
});

const makeRoute =
  ({ queryResponse, messages = [] } = {}) =>
  async (url) => {
    const u = String(url);
    if (u.includes("/query")) return queryResponse;
    if (u.includes("generate_title")) return doneStream();
    if (u.endsWith("/conversations/7")) return { ok: true, json: async () => conversationDetail };
    if (u.includes("fetch_messages")) return { ok: true, json: async () => messages };
    if (u.includes("store_error_message")) return { ok: true };
    return { ok: true, json: async () => [] };
  };

const renderAndSettle = async () => {
  render(<ConversationPage />);
  await waitFor(() => expect(apiClient.get).toHaveBeenCalled());
  await act(async () => {});
  await screen.findByText("SEND");
};

// Resolve a queued read and let the reader loop drain + re-render.
const settle = async () => {
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
  });
};
const pushAndSettle = async (ctrl, str) => {
  ctrl.push(str);
  await settle();
};

beforeEach(() => {
  resetTurnStore();
  Element.prototype.scrollTo = () => {};
  tracedFetchMock.mockReset();
  apiClient.get.mockReset();
  apiClient.get.mockImplementation(async () => []);
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe("NDJSON reader (#90)", () => {
  it("shows the trace strip live (expanded) then auto-collapses on the first answer event", async () => {
    const ctrl = makeControlledStream();
    tracedFetchMock.mockImplementation(makeRoute({ queryResponse: ctrl.response }));

    await renderAndSettle();
    // The 33 ms window opened by the thinking text must stay open for the whole
    // test: the clock is faked and never advanced past the send, so the first
    // answer event lands inside it every time, not by timing luck (#618).
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    fireEvent.click(screen.getByText("SEND"));
    await act(async () => {
      vi.advanceTimersByTime(500);
      await Promise.resolve();
    });
    await settle();

    // Thinking streams first -> strip is the only content, expanded by default.
    await pushAndSettle(ctrl, '{"t":"thinking","text":"I should add the numbers."}\n');
    expect(screen.getByText(/I should add the numbers\./)).toBeTruthy();

    // Tool call + result appear as formatted rows (never raw JSON).
    await pushAndSettle(
      ctrl,
      '{"t":"tool_call","name":"calculator","args":{"expression":"2 + 2"}}\n' +
        '{"t":"tool_result","name":"calculator","text":"4"}\n'
    );
    expect(screen.getByText(/calculator\(2 \+ 2\)/)).toBeTruthy();

    // First answer event -> strip auto-collapses (rows hidden), answer streams
    // into the bubble; the collapsed summary counts 2 steps.
    await pushAndSettle(ctrl, '{"t":"answer","text":"The sum is 4."}\n');
    expect(screen.queryByText(/I should add the numbers\./)).toBeNull();
    expect(screen.getByTestId("answer").textContent).toBe("The sum is 4.");
    expect(screen.getByRole("button", { name: /Reasoning/ }).textContent).toMatch(
      /Reasoning.*2 steps/
    );

    await act(async () => {
      ctrl.push('{"t":"done"}\n');
      ctrl.end();
      await Promise.resolve();
    });
    await settle();
  });

  it("leaves the strip as the reader set it while a hop streams and retracts blank lines", async () => {
    // Many models write "\n\n" before a tool call: nothing to read, so neither
    // that text nor its retraction folds, opens or replaces anything.
    const ctrl = makeControlledStream();
    tracedFetchMock.mockImplementation(makeRoute({ queryResponse: ctrl.response }));
    await renderAndSettle();
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    fireEvent.click(screen.getByText("SEND"));
    const push = async (str) => {
      await pushAndSettle(ctrl, str);
      await act(async () => {
        vi.advanceTimersByTime(100);
      });
    };
    await act(async () => {
      vi.advanceTimersByTime(500);
      await Promise.resolve();
    });
    await settle();
    await push('{"t":"thinking","text":"I should look."}\n');
    const expanded = () => screen.getByTestId("trace-strip").getAttribute("data-expanded");
    expect(expanded()).toBe("true");

    await push('{"t":"answer","text":"\\n\\n"}\n');
    expect(expanded()).toBe("true");

    // Folded by the reader: the retraction does not open it again.
    fireEvent.click(screen.getByTestId("trace-strip-toggle"));
    await push(
      '{"t":"answer_retracted","text":"\\n\\n"}\n{"t":"tool_call","name":"calculator","args":{}}\n'
    );
    expect(expanded()).toBe("false");

    await push('{"t":"answer","text":"Four."}\n');
    expect(screen.getByTestId("answer").textContent).toBe("Four.");
    await act(async () => {
      ctrl.push('{"t":"done"}\n');
      ctrl.end();
      await Promise.resolve();
    });
    await settle();
  });

  it("maps an error event to the red error bubble and mounts no strip", async () => {
    const ctrl = makeControlledStream();
    tracedFetchMock.mockImplementation(makeRoute({ queryResponse: ctrl.response }));

    await renderAndSettle();
    fireEvent.click(screen.getByText("SEND"));
    await settle();

    // Even if the turn produced thinking, an error event ends it as a red bubble.
    await pushAndSettle(ctrl, '{"t":"thinking","text":"trying..."}\n');
    await pushAndSettle(ctrl, '{"t":"error","text":"[ERROR_MESSAGE_SYSTEM] boom"}\n');

    const errorNode = screen.getByText(/boom/);
    expect(errorNode.closest(".text-red-400")).toBeTruthy();
    // The sentinel is rendered as the "❌ " prefix, not shown raw.
    expect(errorNode.textContent).not.toContain("[ERROR_MESSAGE_SYSTEM]");
    // Error turns show no reasoning strip (matches persisted history).
    expect(screen.queryByText(/Reasoning/)).toBeNull();

    await act(async () => {
      ctrl.push('{"t":"done"}\n');
      ctrl.end();
      await Promise.resolve();
    });
    await settle();
  });
});

describe("persisted trace replay (#90)", () => {
  const persisted = [
    { id: 11, sender: "user", content: "add them", starred: false },
    {
      id: 12,
      sender: "llm",
      content: "The sum is 4.",
      starred: false,
      trace: [
        { t: "thinking", text: "I should add the numbers." },
        { t: "tool_call", name: "calculator", args: { expression: "2 + 2" } },
        { t: "tool_result", name: "calculator", text: "4" },
      ],
    },
  ];

  it("renders a collapsed, expandable strip above an assistant message that carries a trace", async () => {
    tracedFetchMock.mockImplementation(makeRoute({ messages: persisted }));
    apiClient.get.mockImplementation(async () => persisted);

    render(<ConversationPage />);
    await waitFor(() => expect(apiClient.get).toHaveBeenCalled());
    await act(async () => {});

    // Collapsed summary present, rows hidden until the user expands.
    const strip = await screen.findByRole("button", { name: /Reasoning/ });
    expect(strip.textContent).toMatch(/Reasoning.*2 steps/);
    expect(screen.queryByText(/I should add the numbers\./)).toBeNull();

    fireEvent.click(strip);
    expect(screen.getByText(/I should add the numbers\./)).toBeTruthy();
    expect(screen.getByText(/calculator\(2 \+ 2\)/)).toBeTruthy();
  });
});
