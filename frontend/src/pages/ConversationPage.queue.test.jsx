// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act } from "@testing-library/react";

// The queue on the conversation page (1.4.0): a message sent while an answer
// is written shows below that answer, marked as queued, until it becomes the
// next turn; a click or Arrow Up in an empty composer brings it back to be
// edited; a discreet notice says where it waits; a failed answer gives the
// queue back to the composer. Where a message goes, its mirror and what a
// failure hands back are the store's (shared/turns/turnStore.queue.test.js);
// the bubble's own controls and the notice's sentences are
// components/QueuedMessage.test.jsx and components/QueueNotice.test.jsx.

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
// The queue rows the backend no longer holds (they slipped into the answer):
// their DELETE answers `{deleted: false}`.
let slippedIds;
// What `fetch_messages` answers.
let fetchRows;
// What `GET /conversations/{id}/queue` answers, by conversation.
let queueRows;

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
  const queueRead = u.match(/conversations\/(\d+)\/queue$/);
  if (queueRead && (options.method ?? "GET") === "GET") {
    return { ok: true, json: async () => queueRows[queueRead[1]] ?? [] };
  }
  if (options.method === "POST" && /conversations\/\d+\/queue$/.test(u)) {
    mirrors.push(body);
    return { ok: true, status: 201, json: async () => body };
  }
  if (options.method === "DELETE" && /conversations\/queue\//.test(u)) {
    deletes.push(u);
    const deleted = !slippedIds.some((queueId) => u.endsWith(`/${queueId}`));
    return { ok: true, json: async () => ({ deleted }) };
  }
  if (u.endsWith("/fetch_messages")) {
    return { ok: true, json: async () => fetchRows };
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
  slippedIds = [];
  fetchRows = [];
  queueRows = {};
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
    // The notice near the composer says where it waits, politely.
    const status = await screen.findByText(notice("queuedHere"));
    expect(status.getAttribute("role")).toBe("status");
    expect(status.getAttribute("aria-live")).toBe("polite");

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

describe("a queued message that slipped into the answer", () => {
  it("stays in the conversation on Stop, with no notice; only the one still queued comes back", async () => {
    await renderPage();
    await startLive();
    sendFromComposer("still queued");
    sendFromComposer("slipped in");
    await waitFor(() => expect(mirrors).toHaveLength(2));
    slippedIds = [mirrors[1].queue_id];
    fetchRows = [
      { id: 1, sender: "user", content: "earlier" },
      { id: 2, sender: "user", content: "first question" },
      { id: 3, sender: "user", content: "slipped in" },
      { id: 4, sender: "llm", content: "Partial" },
    ];
    fireEvent.change(box(), { target: { value: "typed meanwhile" } });

    fireEvent.click(screen.getByTestId("composer-stop"));

    await waitFor(() => expect(box().value).toBe("still queued\n\ntyped meanwhile"));
    // An ordinary message of the conversation, read again: no queued bubble,
    // no label, no notice.
    await waitFor(() =>
      expect(document.querySelector('[data-testid="message"][data-row-id="3"]')).not.toBeNull()
    );
    expect(screen.queryByRole("button", { name: "slipped in" })).toBeNull();
    expect(screen.getAllByText("slipped in")).toHaveLength(1);
    expect(document.querySelector('[data-testid="queue-notice"][data-kind="gone"]')).toBeNull();
    await act(async () => {});
    expect(box().value).toBe("still queued\n\ntyped meanwhile");
    expect(queriesOf("7")).toHaveLength(1);
  });

  it("does not come back on a click when the backend no longer holds it", async () => {
    await renderPage();
    await startLive();
    sendFromComposer("slipped in");
    await waitFor(() => expect(mirrors).toHaveLength(1));
    slippedIds = [mirrors[0].queue_id];

    fireEvent.click(queuedBubble("slipped in"));

    await waitFor(() => expect(deletes).toHaveLength(1));
    await act(async () => {});
    expect(box().value).toBe("");
    expect(document.querySelector('[data-testid="queue-notice"][data-kind="gone"]')).toBeNull();
  });
});

describe("a queued message that slips into the answer (user_injected)", () => {
  // The answer being written has named its question (row 2) and not spoken
  // yet; a message is queued behind it, then slips in.
  const slipIn = async () => {
    await renderPage();
    act(() => sendTurn("7", { question: "first question" }));
    await waitFor(() => expect(queriesOf("7")).toHaveLength(1));
    act(() => queriesOf("7")[0].stream.push({ t: "turn", user_message_id: 2 }));
    await waitFor(() => expect(getSnapshot("7").live.userMessageId).toBe(2));
    act(() =>
      sendTurn("7", { question: "slipped in", images: [PICTURE], imagePaths: ["/pics/p.png"] })
    );
    await waitFor(() => expect(mirrors).toHaveLength(1));
    act(() =>
      queriesOf("7")[0].stream.push({
        t: "user_injected",
        items: [
          {
            queue_id: mirrors[0].queue_id,
            user_message_id: 3,
            content: "slipped in",
            notices: [{ kind: "images_ignored", params: {} }, "some_future_code"],
          },
        ],
      })
    );
    await waitFor(() => expect(screen.queryByRole("button", { name: "slipped in" })).toBeNull());
  };
  const PICTURE = "data:image/png;base64,AAAA";
  const imagesOf = (el) => [...el.querySelectorAll("img")].map((img) => img.getAttribute("src"));
  const userMessages = () =>
    [...document.querySelectorAll('[data-testid="message"][data-sender="user"]')].map((el) =>
      el.querySelector('[data-testid="message-bubble"]')?.textContent.trim()
    );

  it("shows as an ordinary message above the answer being written, its notices under it", async () => {
    await slipIn();

    expect(userMessages()).toEqual(["first question", "slipped in"]);
    const slipped = screen.getByText("slipped in");
    // Above the answer: the typing indicator goes on below it.
    expect(precedes(screen.getByText("first question"), slipped)).toBe(true);
    expect(precedes(slipped, screen.getByTestId("typing"))).toBe(true);
    expect(screen.queryByText(QUEUED)).toBeNull();
    const notices = [...document.querySelectorAll('[data-testid="message-notice"]')];
    expect(notices.map((el) => el.getAttribute("data-kind"))).toEqual([
      "images_ignored",
      "some_future_code",
    ]);
    expect(notices.map((el) => el.textContent)).toEqual([
      i18n.t("chat:notices.images_ignored"),
      i18n.t("chat:noticeUnknown"),
    ]);
    expect(slipped.closest('[data-testid="message"]').contains(notices[0])).toBe(true);
    expect(imagesOf(slipped.closest('[data-testid="message"]'))).toEqual([PICTURE]);
    expect(getSnapshot("7").queue).toHaveLength(0);
  });

  it("comes back into the composer with the taken-back message: the take-back removes it too", async () => {
    await slipIn();

    fireEvent.click(screen.getByTestId("message-take-back"));

    await waitFor(() => expect(box().value).toBe("first question\n\nslipped in"));
    expect(screen.queryByText("slipped in")).toBeNull();
  });

  it("is not doubled by the refetch that follows, which keeps its notices", async () => {
    await slipIn();
    fetchRows = [
      { id: 1, sender: "user", content: "earlier" },
      { id: 2, sender: "user", content: "first question" },
      {
        id: 3,
        sender: "user",
        content: "slipped in",
        trace: [{ t: "notice", kind: "images_ignored", params: {} }],
      },
      { id: 4, sender: "llm", content: "Both answered" },
    ];

    act(() => {
      queriesOf("7")[0].stream.push(
        { t: "answer", text: "Both answered" },
        { t: "done", user_message_id: 2, assistant_message_id: 4 }
      );
      queriesOf("7")[0].stream.end();
    });

    await waitFor(() =>
      expect(document.querySelector('[data-testid="message"][data-row-id="3"]')).not.toBeNull()
    );
    await waitFor(() => expect(getSnapshot("7").settled).toBeNull());
    expect(userMessages()).toEqual(["earlier", "first question", "slipped in"]);
    const row = document.querySelector('[data-testid="message"][data-row-id="3"]');
    expect(
      [...row.querySelectorAll('[data-testid="message-notice"]')].map((el) => el.textContent)
    ).toEqual([i18n.t("chat:notices.images_ignored")]);
    // The picture the session holds stays on the row that covers the bubble.
    expect(imagesOf(row)).toEqual([PICTURE]);
    // Nothing was sent again.
    expect(queriesOf("7")).toHaveLength(1);
  });
});

describe("a row of the backend's queue the window does not know", () => {
  it("shows as a waiting message when the conversation opens, and is sent in its turn", async () => {
    queueRows = {
      7: [
        {
          queue_id: "0b6f2f5e-2a43-4f7e-9a51-7c3d2b1e9f00",
          conversation_id: 7,
          position: 1,
          question: "left behind",
          image_paths: null,
          attachments: null,
        },
      ],
    };
    // Another conversation holds the engine: the adopted message waits.
    act(() => sendTurn("9", { question: "live elsewhere" }));
    await waitFor(() => expect(queriesOf("9")).toHaveLength(1));

    await renderPage();

    const waiting = await screen.findByRole("button", { name: "left behind" });
    expect(describedBy(waiting)).toContain(QUEUED);
    expect(
      document.querySelector('[data-testid="queued-message"]').getAttribute("data-queue-id")
    ).toBe("0b6f2f5e-2a43-4f7e-9a51-7c3d2b1e9f00");
    expect(mirrors).toHaveLength(0);

    act(() => {
      queriesOf("9")[0].stream.push({ t: "done" });
      queriesOf("9")[0].stream.end();
    });
    await waitFor(() => expect(queriesOf("7")).toHaveLength(1));
    expect(queriesOf("7")[0].body.queue_id).toBe("0b6f2f5e-2a43-4f7e-9a51-7c3d2b1e9f00");
    expect(screen.getAllByText("left behind")).toHaveLength(1);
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
    // The Arena's two sides are conversations of their own.
    const sides = ["901", "902"];
    const opening = [...sides];
    tracedFetchMock.mockImplementation(async (url, options = {}) =>
      String(url).endsWith("/conversations/") && options.method === "POST"
        ? { ok: true, json: async () => ({ id: opening.shift() }) }
        : routeFetch(url, options)
    );
    await renderPage();
    act(() => initArena([MODEL]));
    await waitFor(() =>
      expect(getArenaSnapshot().panels.map((panel) => panel.conversationId)).toEqual(sides)
    );
    act(() => sendArena({ question: "compare" }));
    await waitFor(() => expect(queriesOf("901")).toHaveLength(1));

    sendFromComposer("after the arena");

    expect(await screen.findByText(notice("queuedBehindArena"))).toBeTruthy();
    expect(queriesOf("7")).toHaveLength(0);
    act(() => queriesOf("901")[0].stream.end());
    // Sent before it, the other side answers first.
    await waitFor(() => expect(queriesOf("902")).toHaveLength(1));
    expect(queriesOf("7")).toHaveLength(0);
    act(() => queriesOf("902")[0].stream.end());
    await waitFor(() => expect(queriesOf("7")).toHaveLength(1));
    expect(queriesOf("7")[0].body.question).toBe("after the arena");
    expect(getArenaSnapshot().running).toBe(false);
  });
});

describe("an ephemeral conversation's queue", () => {
  // Mirrored like any other: the backend takes a message into the answer
  // being written from its queue. Its rows go with the conversation when the
  // user leaves it, and the settle drops them.
  it("is mirrored, and the message is sent naming its row", async () => {
    detailExtra = { ephemeral: true };
    await renderPage();
    await startLive();
    sendFromComposer("queued here");
    await waitFor(() => expect(mirrors).toHaveLength(1));
    expect(mirrors[0].question).toBe("queued here");

    act(() => {
      queriesOf("7")[0].stream.push({ t: "done" });
      queriesOf("7")[0].stream.end();
    });

    await waitFor(() => expect(queriesOf("7")).toHaveLength(2));
    expect(queriesOf("7")[1].body.queue_id).toBe(mirrors[0].queue_id);
  });

  it("gives back on Stop only what the backend still held", async () => {
    detailExtra = { ephemeral: true };
    await renderPage();
    await startLive();
    sendFromComposer("still queued");
    sendFromComposer("slipped in");
    await waitFor(() => expect(mirrors).toHaveLength(2));
    slippedIds = [mirrors[1].queue_id];

    fireEvent.click(screen.getByTestId("composer-stop"));

    await waitFor(() => expect(deletes).toHaveLength(2));
    await waitFor(() => expect(box().value).toBe("still queued"));
    await act(async () => {});
    expect(box().value).toBe("still queued");
  });
});
