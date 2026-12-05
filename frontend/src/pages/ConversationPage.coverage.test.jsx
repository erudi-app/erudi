// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act } from "@testing-library/react";

// Row coverage of the turn store's tail (#303): only rows persisted AFTER the
// turn was sent (above its baseline) may cover its bubbles, one row per
// bubble. Re-sending the same text — or a second image-only message — never
// hides the new bubble behind an old identical row, an old row never releases
// a settled turn, and the session's image bytes decorate only the newest
// matching row. A slow older refetch never overwrites a newer one either.

const { tracedFetchMock, navigateMock, askPayload } = vi.hoisted(() => ({
  tracedFetchMock: vi.fn(),
  navigateMock: vi.fn(),
  // What the stubbed composer sends: [question, images, imagePaths].
  askPayload: { current: ["hello", [], []] },
}));

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn(async () => []) },
  apiClient: { get: vi.fn(async () => []) },
  tracedFetch: tracedFetchMock,
}));

vi.mock("react-router-dom", () => ({
  useParams: () => ({ id: "7" }),
  useNavigate: () => navigateMock,
}));

vi.mock("../components/Sidebar", () => ({ default: () => null }));
vi.mock("../components/ChatCollapsibleSection", () => ({ default: () => null }));
vi.mock("../components/ConversationHeader", () => ({ default: () => null }));
vi.mock("../components/TypingIndicator", () => ({ default: () => null }));
vi.mock("../components/MarkdownRenderer", () => ({
  default: ({ content }) => <div data-testid="answer">{content}</div>,
}));
vi.mock("../components/QuestionInput", () => ({
  default: ({ onSend }) => <button onClick={() => onSend(...askPayload.current)}>SEND</button>,
}));

import ConversationPage from "./ConversationPage.jsx";
import apiClient from "../services/api/client";
import { resetTurnStore, stop } from "../shared/turns/turnStore";

const encoder = new TextEncoder();

function controlledStream() {
  const queue = [];
  let waiting = null;
  let rejectWaiting = null;
  let ended = false;
  let failure = null;
  const deliver = (chunk) => {
    if (waiting) {
      const resolve = waiting;
      waiting = null;
      rejectWaiting = null;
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
            new Promise((resolve, reject) => {
              if (failure) reject(failure);
              else if (queue.length) resolve(queue.shift());
              else if (ended) resolve({ done: true, value: undefined });
              else {
                waiting = resolve;
                rejectWaiting = reject;
              }
            }),
        }),
      },
    },
    push: (line) => deliver({ done: false, value: encoder.encode(line + "\n") }),
    end: () => {
      ended = true;
      deliver({ done: true, value: undefined });
    },
    // Real fetch rejects a pending read when the request's signal aborts.
    bindSignal: (signal) =>
      signal?.addEventListener("abort", () => {
        failure = Object.assign(new Error("Aborted"), { name: "AbortError" });
        if (rejectWaiting) {
          const reject = rejectWaiting;
          waiting = null;
          rejectWaiting = null;
          reject(failure);
        }
      }),
  };
}

let rows;
let queryStreams;
let queries;
let querySignals;
// Resolvers for refetch reads held open: holdFetch[n] gates the n-th
// fetch_messages call (1-based).
let fetchCount;
let heldFetches;

const routeFetch = async (url, options = {}) => {
  const u = String(url);
  if (u.includes("/query")) {
    queries += 1;
    const stream = queryStreams[queries - 1];
    stream.bindSignal(options.signal);
    querySignals.push(options.signal);
    return stream.response;
  }
  if (u.includes("/fetch_messages")) {
    fetchCount += 1;
    const rowsNow = rows.slice();
    const hold = heldFetches.get(fetchCount);
    if (hold) {
      await hold.promise;
      return { ok: true, json: async () => hold.rows };
    }
    return { ok: true, json: async () => rowsNow };
  }
  if (u.endsWith("/conversations/7")) {
    return {
      ok: true,
      json: async () => ({
        id: 7,
        name: "Named chat",
        llm_id: 1,
        temperature: 0.7,
        top_p: 0.9,
        max_tokens: 512,
        custom_prompt: "",
        messages: rows,
      }),
    };
  }
  return { ok: true, json: async () => [] };
};

const userBubbles = (text) =>
  Array.from(document.querySelectorAll("pre")).filter((n) => n.textContent === text);
const answers = () => screen.queryAllByTestId("answer").map((n) => n.textContent);

const renderAndSettle = async () => {
  const view = render(<ConversationPage />);
  await waitFor(() => expect(apiClient.get).toHaveBeenCalled());
  await act(async () => {});
  await screen.findByText("SEND");
  return view;
};

beforeEach(() => {
  Element.prototype.scrollTo = () => {};
  resetTurnStore();
  rows = [];
  queries = 0;
  querySignals = [];
  fetchCount = 0;
  heldFetches = new Map();
  queryStreams = [controlledStream(), controlledStream()];
  askPayload.current = ["hello", [], []];
  tracedFetchMock.mockReset();
  tracedFetchMock.mockImplementation(routeFetch);
  apiClient.get.mockReset();
  apiClient.get.mockImplementation(async (path) =>
    String(path).includes("fetch_messages") ? rows.slice() : []
  );
});
afterEach(cleanup);

describe("tail coverage against old identical rows", () => {
  it("shows the re-sent message although an old row carries the same text", async () => {
    rows = [
      { id: 1, sender: "user", content: "continue" },
      { id: 2, sender: "llm", content: "sure" },
    ];
    askPayload.current = ["continue", [], []];
    await renderAndSettle();

    fireEvent.click(screen.getByText("SEND"));
    await act(async () => {
      queryStreams[0].push('{"t":"answer","text":"going on"}');
    });
    await waitFor(() => expect(answers()).toContain("going on"));
    // The old "continue" row and the live bubble BOTH show.
    expect(userBubbles("continue")).toHaveLength(2);

    // The turn persists its own rows: the tail collapses onto them, one each.
    rows = [
      ...rows,
      { id: 3, sender: "user", content: "continue" },
      { id: 4, sender: "llm", content: "going on" },
    ];
    await act(async () => {
      queryStreams[0].push('{"t":"done"}');
      queryStreams[0].end();
    });
    await waitFor(() => expect(userBubbles("continue")).toHaveLength(2));
    expect(answers().filter((t) => t === "going on")).toHaveLength(1);
  });

  it("shows a second image-only message although an old image-only row exists", async () => {
    rows = [{ id: 1, sender: "user", content: "[image_path:%2Ftmp%2Fold.png]" }];
    askPayload.current = ["", ["data:image/png;base64,NEW"], ["/tmp/new.png"]];
    await renderAndSettle();

    fireEvent.click(screen.getByText("SEND"));
    await act(async () => {
      queryStreams[0].push('{"t":"answer","text":"nice picture"}');
    });
    await waitFor(() => expect(answers()).toContain("nice picture"));
    // The live bubble shows its image: the old image-only row (same empty
    // display text) did not swallow it.
    expect(
      Array.from(document.querySelectorAll("img")).filter((img) => img.src.includes("base64,NEW"))
    ).toHaveLength(1);
    await act(async () => {
      queryStreams[0].push('{"t":"done"}');
      queryStreams[0].end();
    });
  });

  it("decorates only the newest matching row with the session's image bytes", async () => {
    rows = [{ id: 1, sender: "user", content: "[image_path:%2Ftmp%2Fold.png]" }];
    askPayload.current = ["", ["data:image/png;base64,NEW"], ["/tmp/new.png"]];
    await renderAndSettle();

    fireEvent.click(screen.getByText("SEND"));
    await act(async () => {
      queryStreams[0].push('{"t":"answer","text":"nice picture"}');
    });
    await waitFor(() => expect(answers()).toContain("nice picture"));

    rows = [
      ...rows,
      { id: 3, sender: "user", content: "[image_path:%2Ftmp%2Fnew.png]" },
      { id: 4, sender: "llm", content: "nice picture" },
    ];
    await act(async () => {
      queryStreams[0].push('{"t":"done"}');
      queryStreams[0].end();
    });
    // One image in the thread: the NEW row's. The old image-only row never
    // inherits another turn's bytes.
    await waitFor(() =>
      expect(
        Array.from(document.querySelectorAll("img")).filter((img) => img.src.includes("base64,NEW"))
      ).toHaveLength(1)
    );
  });

  it("keeps the settled turn until rows NEWER than it cover it: an old identical row releases nothing", async () => {
    rows = [
      { id: 1, sender: "user", content: "ping" },
      { id: 2, sender: "llm", content: "pong" },
    ];
    askPayload.current = ["ping", [], []];
    await renderAndSettle();

    fireEvent.click(screen.getByText("SEND"));
    await act(async () => {
      queryStreams[0].push('{"t":"answer","text":"pong"}');
    });
    await waitFor(() => expect(answers()).toContain("pong"));

    // The end-of-turn refetch raced the insert: it returns the OLD rows only.
    // The settled turn must stay on screen — the old identical pair does not
    // release it.
    await act(async () => {
      queryStreams[0].push('{"t":"done"}');
      queryStreams[0].end();
    });
    await waitFor(() => expect(userBubbles("ping")).toHaveLength(2));
    expect(answers().filter((t) => t === "pong")).toHaveLength(2);

    // A later refetch carries the turn's own rows: the tail collapses.
    rows = [
      ...rows,
      { id: 3, sender: "user", content: "ping" },
      { id: 4, sender: "llm", content: "pong" },
    ];
    askPayload.current = ["unrelated", [], []];
    fireEvent.click(screen.getByText("SEND"));
    await act(async () => {
      queryStreams[1].push('{"t":"answer","text":"other"}\n{"t":"done"}');
      queryStreams[1].end();
    });
    await waitFor(() => expect(userBubbles("ping")).toHaveLength(2));
    expect(answers().filter((t) => t === "pong")).toHaveLength(2);
  });
});

describe("a settled turn without done", () => {
  it("is covered by what the backend persisted, trace included: the first assistant row after its user row", async () => {
    rows = [
      { id: 1, sender: "user", content: "earlier" },
      { id: 2, sender: "llm", content: "before" },
    ];
    askPayload.current = ["go on", [], []];
    await renderAndSettle();

    fireEvent.click(screen.getByText("SEND"));
    // The model reasons, writes no word, and the turn is stopped: the
    // accumulated text ("") with a trace never matches what the backend
    // persisted (the interrupted marker).
    await act(async () => {
      queryStreams[0].push('{"t":"turn","user_message_id":3}');
      queryStreams[0].push('{"t":"thinking","text":"weighing it"}');
    });
    await waitFor(() => expect(screen.queryByText(/^Reasoning/)).toBeTruthy());

    // The backend persists the user row and the marker before the stop's
    // refetch reads them.
    rows = [
      ...rows,
      { id: 3, sender: "user", content: "go on" },
      { id: 4, sender: "llm", content: "[The answer was interrupted.]", trace: null },
    ];
    await act(async () => {
      stop("7");
    });

    // The persisted rows are authoritative: the tail's reasoning-strip bubble
    // goes, the muted label stands alone, the settled turn is released.
    await screen.findByText("Answer interrupted");
    await waitFor(() => expect(screen.queryByText(/^Reasoning/)).toBeNull());
    expect(userBubbles("go on")).toHaveLength(1);
  });
});

describe("refetch ordering", () => {
  it("drops a slow older refetch that lands after a newer one", async () => {
    rows = [{ id: 1, sender: "user", content: "start" }];
    await renderAndSettle();
    const fetchesAfterLoad = fetchCount;

    // Turn 1 runs; its end-of-turn refetch is held open.
    let releaseStale;
    heldFetches.set(fetchesAfterLoad + 1, {
      promise: new Promise((resolve) => {
        releaseStale = resolve;
      }),
      rows: [{ id: 1, sender: "user", content: "start" }], // stale: misses both turns
    });
    askPayload.current = ["first", [], []];
    fireEvent.click(screen.getByText("SEND"));
    await act(async () => {
      queryStreams[0].push('{"t":"answer","text":"one"}\n{"t":"done"}');
      queryStreams[0].end();
    });

    // Turn 2 runs and its refetch lands with everything persisted.
    rows = [
      { id: 1, sender: "user", content: "start" },
      { id: 2, sender: "user", content: "first" },
      { id: 3, sender: "llm", content: "one" },
      { id: 4, sender: "user", content: "second" },
      { id: 5, sender: "llm", content: "two" },
    ];
    askPayload.current = ["second", [], []];
    fireEvent.click(screen.getByText("SEND"));
    await act(async () => {
      queryStreams[1].push('{"t":"answer","text":"two"}\n{"t":"done"}');
      queryStreams[1].end();
    });
    await waitFor(() => expect(answers()).toContain("two"));
    await waitFor(() => expect(userBubbles("second")).toHaveLength(1));

    // The stale refetch lands LAST: it must not erase the newer rows.
    await act(async () => {
      releaseStale();
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(userBubbles("second")).toHaveLength(1);
    expect(answers().filter((t) => t === "two")).toHaveLength(1);
  });
});
