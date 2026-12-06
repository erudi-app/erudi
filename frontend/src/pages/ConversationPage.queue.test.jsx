// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act } from "@testing-library/react";

// The queue on the conversation page (1.4.0): a message sent while an answer
// is written shows below that answer, marked as queued, until it becomes the
// next turn; a click or Arrow Up in an empty composer brings it back to be
// edited; a discreet notice says where it waits; a failed answer gives the
// queue back to the composer.

const { tracedFetchMock, navigateMock, locationMock, loggerMock } = vi.hoisted(() => ({
  tracedFetchMock: vi.fn(),
  navigateMock: vi.fn(),
  locationMock: { pathname: "/conversation/7", state: null },
  loggerMock: { log: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() },
}));

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn(async () => []) },
  apiClient: { get: vi.fn(async () => []) },
  tracedFetch: tracedFetchMock,
}));

vi.mock("../utils/logger", async (importOriginal) => {
  const mod = await importOriginal();
  return { ...mod, createLogger: () => loggerMock };
});

vi.mock("react-router-dom", () => ({
  useParams: () => ({ id: "7" }),
  useNavigate: () => navigateMock,
  useLocation: () => locationMock,
}));

vi.mock("../components/Sidebar", () => ({ default: () => null }));
vi.mock("../components/ChatCollapsibleSection", () => ({ default: () => null }));
vi.mock("../components/ConversationHeader", () => ({ default: () => null }));
vi.mock("../components/TypingIndicator", () => ({
  default: () => <span data-testid="typing" />,
}));
vi.mock("../components/TraceStrip", () => ({ default: () => null }));
vi.mock("../components/MarkdownRenderer", () => ({
  default: ({ content }) => <div data-testid="answer">{content}</div>,
}));

import ConversationPage from "./ConversationPage.jsx";
import apiClient from "../services/api/client";
import { resetTurnStore, send as sendTurn, getSnapshot } from "../shared/turns/turnStore";
import {
  getArenaSnapshot,
  initArena,
  resetArenaStore,
  sendArena,
} from "../shared/turns/arenaStore";
import { resetComposerDrafts, takeRestores } from "../shared/composerDrafts";
import i18n from "../i18n";

const QUEUED = "Queued";
// A queued message is a control named by its own text.
const queuedBubble = (text) => screen.getByRole("button", { name: text });
const describedBy = (el) =>
  document.getElementById(el.getAttribute("aria-describedby")).textContent;
const notice = (kind) => i18n.t(`chat:queue.notice.${kind}`);

const encoder = new TextEncoder();

/** A /query stream fed on demand; a pending read fails when its request aborts. */
function controlledStream(signal) {
  const chunks = [];
  let waiting = null;
  let ended = false;
  let failure = null;
  const wake = () => {
    if (!waiting) return;
    const { resolve, reject } = waiting;
    if (failure) {
      waiting = null;
      reject(failure);
    } else if (chunks.length) {
      waiting = null;
      resolve(chunks.shift());
    } else if (ended) {
      waiting = null;
      resolve({ done: true, value: undefined });
    }
  };
  signal?.addEventListener("abort", () => {
    failure = Object.assign(new Error("Aborted"), { name: "AbortError" });
    wake();
  });
  return {
    response: {
      ok: true,
      body: {
        getReader: () => ({
          read: () =>
            new Promise((resolve, reject) => {
              waiting = { resolve, reject };
              wake();
            }),
        }),
      },
    },
    push: (...events) => {
      events.forEach((e) =>
        chunks.push({ done: false, value: encoder.encode(`${JSON.stringify(e)}\n`) })
      );
      wake();
    },
    end: () => {
      ended = true;
      wake();
    },
    fail: (error) => {
      failure = error;
      wake();
    },
  };
}

let queries;
let mirrors;
let deletes;
let detailExtra;

const routeFetch = async (url, options = {}) => {
  const u = String(url);
  const body = options.body ? JSON.parse(options.body) : undefined;
  // The conversation's model is installed: the composer is usable.
  if (u.endsWith("/llms/local")) {
    return { ok: true, json: async () => [{ id: 1, name: "Qwen3-4B" }] };
  }
  const query = u.match(/conversations\/(\d+)\/query$/);
  if (query) {
    const stream = controlledStream(options.signal);
    queries.push({ id: query[1], body, stream });
    return stream.response;
  }
  if (options.method === "POST" && /conversations\/\d+\/queue$/.test(u)) {
    mirrors.push(body);
    return { ok: true, status: 201, json: async () => body };
  }
  if (options.method === "DELETE" && /conversations\/queue\//.test(u)) {
    deletes.push(u);
    return { ok: true, json: async () => ({ deleted: true }) };
  }
  const conv = u.match(/conversations\/(\d+)$/);
  if (conv) {
    return {
      ok: true,
      json: async () => ({
        id: Number(conv[1]),
        name: "Named chat",
        messages: [{ id: 1, sender: "user", content: "earlier" }],
        llm_id: 1,
        temperature: 0.7,
        top_p: 0.9,
        max_tokens: 512,
        custom_prompt: "",
        ...detailExtra,
      }),
    };
  }
  return { ok: true, json: async () => [] };
};

const box = () => screen.getByRole("combobox");

const renderPage = async () => {
  render(<ConversationPage />);
  await waitFor(() => expect(apiClient.get).toHaveBeenCalled());
  await act(async () => {});
  await screen.findByRole("combobox");
};

const sendFromComposer = (text) => {
  fireEvent.change(box(), { target: { value: text } });
  fireEvent.keyDown(box(), { key: "Enter" });
};

const queriesOf = (id) => queries.filter((q) => q.id === id);

// The conversation's own answer, being written.
const startLive = async () => {
  act(() => sendTurn("7", { question: "first question" }));
  await waitFor(() => expect(queriesOf("7")).toHaveLength(1));
  act(() => queriesOf("7")[0].stream.push({ t: "answer", text: "Partial" }));
  await screen.findByText("Partial");
};

// Whether `a` comes before `b` in the document.
const precedes = (a, b) => Boolean(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING);

beforeEach(() => {
  resetTurnStore();
  resetArenaStore();
  resetComposerDrafts();
  vi.clearAllMocks();
  queries = [];
  mirrors = [];
  deletes = [];
  detailExtra = {};
  Element.prototype.scrollTo = () => {};
  apiClient.get.mockImplementation(async () => []);
  tracedFetchMock.mockImplementation(routeFetch);
});

afterEach(() => {
  cleanup();
  resetArenaStore();
});

describe("a message queued in this conversation", () => {
  it("shows below the live answer, marked as queued, and settles as the next turn", async () => {
    await renderPage();
    await startLive();
    sendFromComposer("second question");

    const queued = await screen.findByRole("button", { name: "second question" });
    expect(describedBy(queued)).toContain(QUEUED);
    expect(queued.className).toContain("opacity-60");
    expect(precedes(screen.getByText("Partial"), queued)).toBe(true);

    // The answer grows: the queued message stays below it.
    act(() => queriesOf("7")[0].stream.push({ t: "answer", text: " and more" }));
    await screen.findByText("Partial and more");
    expect(precedes(screen.getByText("Partial and more"), queued)).toBe(true);

    // The answer ends: the queued message becomes the next turn.
    act(() => {
      queriesOf("7")[0].stream.push({ t: "done" });
      queriesOf("7")[0].stream.end();
    });
    await waitFor(() => expect(queriesOf("7")).toHaveLength(2));
    expect(queriesOf("7")[1].body.question).toBe("second question");
    expect(queriesOf("7")[1].body.queue_id).toBe(mirrors[0].queue_id);
    await waitFor(() =>
      expect(screen.queryByRole("button", { name: "second question" })).toBeNull()
    );
    expect(screen.getByText("second question")).toBeTruthy();
    expect(screen.queryByText(QUEUED)).toBeNull();
  });

  it("comes back into the composer on a click, above what is typed, and leaves the queue", async () => {
    await renderPage();
    await startLive();
    sendFromComposer("queued text");
    await waitFor(() => expect(mirrors).toHaveLength(1));
    fireEvent.change(box(), { target: { value: "typed meanwhile" } });

    const queued = queuedBubble("queued text");
    queued.focus();
    fireEvent.click(queued);

    await waitFor(() => expect(box().value).toBe("queued text\n\ntyped meanwhile"));
    // The focus goes back to the composer, to edit it.
    await waitFor(() => expect(document.activeElement).toBe(box()));
    expect(screen.queryByRole("button", { name: "queued text" })).toBeNull();
    expect(getSnapshot("7").queue).toHaveLength(0);
    await waitFor(() => expect(deletes).toHaveLength(1));
    expect(deletes[0]).toContain(mirrors[0].queue_id);
  });

  it("comes back from the keyboard too (Enter on the focused message)", async () => {
    await renderPage();
    await startLive();
    sendFromComposer("by keyboard");
    const queued = await screen.findByRole("button", { name: "by keyboard" });
    queued.focus();
    fireEvent.keyDown(queued, { key: "Enter" });
    await waitFor(() => expect(box().value).toBe("by keyboard"));
    await waitFor(() => expect(document.activeElement).toBe(box()));
  });

  it("stays put when its text is being selected", async () => {
    await renderPage();
    await startLive();
    sendFromComposer("select me");
    const queued = await screen.findByRole("button", { name: "select me" });
    fireEvent.mouseDown(queued, { clientX: 5, clientY: 5 });
    fireEvent.click(queued, { clientX: 80, clientY: 5 });
    await act(async () => {});
    expect(getSnapshot("7").queue).toHaveLength(1);
    expect(box().value).toBe("");
  });

  it("Arrow Up in an empty composer brings back the LAST queued message only", async () => {
    await renderPage();
    await startLive();
    sendFromComposer("one");
    sendFromComposer("two");
    await waitFor(() => expect(getSnapshot("7").queue).toHaveLength(2));

    // With text typed, Arrow Up is the caret's.
    fireEvent.change(box(), { target: { value: "x" } });
    fireEvent.keyDown(box(), { key: "ArrowUp" });
    expect(getSnapshot("7").queue).toHaveLength(2);

    fireEvent.change(box(), { target: { value: "" } });
    fireEvent.keyDown(box(), { key: "ArrowUp" });
    await waitFor(() => expect(box().value).toBe("two"));
    expect(getSnapshot("7").queue.map((q) => q.user.content)).toEqual(["one"]);

    // A sent message is never taken: with nothing queued, nothing comes back.
    fireEvent.change(box(), { target: { value: "" } });
    fireEvent.keyDown(box(), { key: "ArrowUp" });
    await waitFor(() => expect(box().value).toBe("one"));
    fireEvent.change(box(), { target: { value: "" } });
    fireEvent.keyDown(box(), { key: "ArrowUp" });
    await act(async () => {});
    expect(box().value).toBe("");
  });

  it("comes back into the composer, in order, when the answer fails", async () => {
    await renderPage();
    await startLive();
    sendFromComposer("two");
    sendFromComposer("three");
    act(() => {
      queriesOf("7")[0].stream.push(
        { t: "turn", user_message_id: 2 },
        { t: "error", text: "[ERROR_MESSAGE_SYSTEM] boom" },
        { t: "done" }
      );
      queriesOf("7")[0].stream.end();
    });
    await waitFor(() => expect(box().value).toBe("two\n\nthree"));
    expect(queriesOf("7")).toHaveLength(1);
    expect(screen.queryByRole("button", { name: "two" })).toBeNull();
  });

  it("comes back into its own conversation's draft when the page shows another one", async () => {
    await renderPage();
    // Conversation 9 answers out of sight, a message queued behind it; this
    // page's conversation waits too.
    act(() => sendTurn("9", { question: "live elsewhere" }));
    await waitFor(() => expect(queriesOf("9")).toHaveLength(1));
    sendFromComposer("waiting here");
    act(() => sendTurn("9", { question: "queued there" }));
    act(() => {
      queriesOf("9")[0].stream.push(
        { t: "turn", user_message_id: 2 },
        { t: "error", text: "[ERROR_MESSAGE_SYSTEM] boom" },
        { t: "done" }
      );
      queriesOf("9")[0].stream.end();
    });
    // This conversation goes on; 9's queued message waits for 9's composer.
    await waitFor(() => expect(queriesOf("7")).toHaveLength(1));
    expect(queriesOf("9")).toHaveLength(1);
    expect(box().value).toBe("");
    expect(takeRestores("9").map((content) => content.text)).toEqual(["queued there"]);
  });
});

describe("a message whose question never reached the backend", () => {
  it("comes back into the composer, the red line staying in the thread", async () => {
    await renderPage();
    sendFromComposer("lost on the way");
    await waitFor(() => expect(queriesOf("7")).toHaveLength(1));
    act(() => queriesOf("7")[0].stream.fail(new TypeError("network error")));
    await waitFor(() => expect(box().value).toBe("lost on the way"));
    expect(
      await screen.findByText(i18n.t("chat:errors.connectionInterrupted"), { exact: false })
    ).toBeTruthy();
  });
});

describe("the notice near the composer", () => {
  it("says the message is queued in this conversation", async () => {
    await renderPage();
    await startLive();
    sendFromComposer("next");
    const status = await screen.findByText(notice("queuedHere"));
    expect(status.getAttribute("role")).toBe("status");
    expect(status.getAttribute("aria-live")).toBe("polite");
  });

  it("says, differently, that it waits behind another conversation", async () => {
    await renderPage();
    act(() => sendTurn("9", { question: "elsewhere" }));
    await waitFor(() => expect(queriesOf("9")).toHaveLength(1));
    sendFromComposer("mine");
    expect(await screen.findByText(notice("queuedBehind"))).toBeTruthy();
    expect(screen.queryByText(notice("queuedHere"))).toBeNull();
    // Waiting behind another conversation, the message still shows as queued.
    expect(describedBy(queuedBubble("mine"))).toContain(QUEUED);
  });

  it("says, with a third sentence, that it waits behind the Arena, and starts after it", async () => {
    // The real Arena store takes the slot: a comparison runs (two panels on
    // the installed model), then a message is sent here.
    const MODEL = { id: 1, name: "Qwen3-4B" };
    apiClient.get.mockImplementation(async (path) => (path === "/llms/local" ? [MODEL] : []));
    const arenaStreams = [];
    tracedFetchMock.mockImplementation(async (url, options = {}) => {
      if (String(url).includes("/arena/")) {
        const stream = controlledStream(options.signal);
        arenaStreams.push(stream);
        return stream.response;
      }
      return routeFetch(url, options);
    });
    await renderPage();
    act(() => {
      initArena([MODEL]);
      sendArena({ question: "compare" });
    });
    await waitFor(() => expect(arenaStreams).toHaveLength(2));

    sendFromComposer("after the arena");

    expect(await screen.findByText(notice("queuedBehindArena"))).toBeTruthy();
    expect(queriesOf("7")).toHaveLength(0);
    act(() => arenaStreams.forEach((stream) => stream.end()));
    await waitFor(() => expect(queriesOf("7")).toHaveLength(1));
    expect(queriesOf("7")[0].body.question).toBe("after the arena");
    expect(getArenaSnapshot().running).toBe(false);
  });

  it("shows nothing for a message that starts at once", async () => {
    await renderPage();
    sendFromComposer("right away");
    await waitFor(() => expect(queriesOf("7")).toHaveLength(1));
    expect(screen.queryByText(notice("queuedHere"))).toBeNull();
    expect(mirrors).toHaveLength(0);
  });

  it("says a queued message the backend no longer held was not sent again", async () => {
    await renderPage();
    await startLive();
    sendFromComposer("already settled");
    await waitFor(() => expect(mirrors).toHaveLength(1));
    act(() => {
      queriesOf("7")[0].stream.push({ t: "done" });
      queriesOf("7")[0].stream.end();
    });
    await waitFor(() => expect(queriesOf("7")).toHaveLength(2));
    act(() => {
      queriesOf("7")[1].stream.push(
        { t: "error", text: "[ERROR_MESSAGE_SYSTEM] gone", refused: "queue_item_gone" },
        { t: "done" }
      );
      queriesOf("7")[1].stream.end();
    });
    expect(await screen.findByText(notice("gone"))).toBeTruthy();
    expect(screen.queryByText("[ERROR_MESSAGE_SYSTEM] gone")).toBeNull();
  });
});

describe("an ephemeral conversation's queue", () => {
  it("is never mirrored", async () => {
    detailExtra = { ephemeral: true };
    await renderPage();
    await startLive();
    sendFromComposer("not kept");
    await waitFor(() => expect(getSnapshot("7").queue).toHaveLength(1));
    await act(async () => {});
    expect(mirrors).toHaveLength(0);
  });
});
