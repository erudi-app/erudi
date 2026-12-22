// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act } from "@testing-library/react";

// Take back my message (1.4.0): on the message whose answer is being written,
// an action stops the turn, has the backend remove the exchange by the turn's
// id, and puts the message back in the composer with its images and
// documents, followed by the messages queued behind it. Nothing typed is ever
// lost, whatever the backend says.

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
import {
  resetTurnStore,
  send as sendTurn,
  getSnapshot,
  stop as stopTurn,
  retract,
} from "../shared/turns/turnStore";
import { resetComposerDrafts } from "../shared/composerDrafts";

const DEFAULT_NAME = "New Conversation";
const TAKE_BACK = "Take back my message";
const IMG_A = "data:image/png;base64,AAAA";
const IMG_B = "data:image/png;base64,BBBB";
const PASTED_PATH = "/data/erudi/pasted-images/paste-1-abc.png";
const PICKED_PATH = "/Users/me/Pictures/photo.png";

const encoder = new TextEncoder();

const openStream = (signal, ...events) => {
  const queue = events.map((e) => ({
    done: false,
    value: encoder.encode(`${JSON.stringify(e)}\n`),
  }));
  return {
    ok: true,
    body: {
      getReader: () => ({
        read: () =>
          queue.length
            ? Promise.resolve(queue.shift())
            : new Promise((_, reject) =>
                signal.addEventListener("abort", () =>
                  reject(Object.assign(new Error("Aborted"), { name: "AbortError" }))
                )
              ),
      }),
    },
  };
};

const finishedStream = () => {
  const queue = [
    { done: false, value: encoder.encode('{"t":"answer","text":"ok"}\n') },
    { done: false, value: encoder.encode('{"t":"done"}\n') },
    { done: true, value: undefined },
  ];
  return { ok: true, body: { getReader: () => ({ read: async () => queue.shift() }) } };
};

const titleStream = () => {
  const queue = [
    { done: false, value: encoder.encode("A title") },
    { done: true, value: undefined },
  ];
  return { ok: true, body: { getReader: () => ({ read: async () => queue.shift() }) } };
};

let queries;
let retracts;
let titles;
let retractAnswer;
let conversationRows;
let queryStream;

const routeFetch = async (url, options = {}) => {
  const u = String(url);
  if (u.includes("generate_title")) {
    titles.push(u);
    return titleStream();
  }
  const match = u.match(/conversations\/(\d+)\/query/);
  if (match) {
    queries.push({ body: JSON.parse(options.body), signal: options.signal });
    return queryStream(options.signal);
  }
  const retractMatch = u.match(/conversations\/(\d+)\/turns\/([^/]+)\/retract$/);
  if (retractMatch) {
    retracts.push({ id: retractMatch[1], turnId: retractMatch[2], method: options.method });
    return retractAnswer();
  }
  if (u.match(/conversations\/(\d+)$/)) {
    return {
      ok: true,
      json: async () => ({
        id: 7,
        name: DEFAULT_NAME,
        messages: conversationRows,
        llm_id: 1,
        temperature: 0.7,
        top_p: 0.9,
        max_tokens: 512,
        custom_prompt: "",
      }),
    };
  }
  if (u.includes("fetch_messages")) return { ok: true, json: async () => conversationRows };
  return { ok: true, json: async () => [] };
};

const box = () => screen.getByRole("combobox");

const renderPage = async () => {
  render(<ConversationPage />);
  await waitFor(() => expect(apiClient.get).toHaveBeenCalled());
  await act(async () => {});
  await screen.findByRole("combobox");
};

const savePasted = vi.fn();

beforeEach(() => {
  resetTurnStore();
  resetComposerDrafts();
  vi.clearAllMocks();
  queries = [];
  retracts = [];
  titles = [];
  conversationRows = [{ id: 1, sender: "user", content: "earlier" }];
  retractAnswer = async () => ({
    ok: true,
    json: async () => ({ removed: true, title_reset: false }),
  });
  queryStream = (signal) => openStream(signal, { t: "answer", text: "Partial" });
  savePasted.mockReset();
  savePasted.mockResolvedValue("/data/erudi/pasted-images/paste-resaved.png");
  window.imageAPI = { savePasted };
  Element.prototype.scrollTo = () => {};
  apiClient.get.mockImplementation(async (path) =>
    String(path).includes("fetch_messages") ? conversationRows.slice() : []
  );
  tracedFetchMock.mockImplementation(routeFetch);
});

afterEach(cleanup);

const startLive = async (payload = { question: "my question" }) => {
  act(() => sendTurn("7", payload));
  await waitFor(() => expect(queries).toHaveLength(1));
  await screen.findByText("Partial");
};

describe("Take back my message on the conversation page", () => {
  it("is offered on the live user message only, by hover and by keyboard", async () => {
    await renderPage();
    expect(screen.queryByRole("button", { name: TAKE_BACK })).toBeNull();

    await startLive();
    const buttons = screen.getAllByRole("button", { name: TAKE_BACK });
    expect(buttons).toHaveLength(1);
    // Revealed by hover and by focus, in the row of the message actions: first.
    const row = buttons[0].parentElement;
    expect(row.className).toContain("group-hover:opacity-100");
    expect(row.className).toContain("group-focus-within:opacity-100");
    expect(row.firstElementChild).toBe(buttons[0]);
    // Not on the earlier message: it is the live bubble's own action.
    expect(screen.getByText("earlier")).toBeTruthy();
    buttons[0].focus();
    expect(document.activeElement).toBe(buttons[0]);
  });

  it("gives way to Delete on the answer once the turn has ended", async () => {
    queryStream = () => finishedStream();
    await renderPage();
    conversationRows = [
      { id: 1, sender: "user", content: "earlier" },
      { id: 2, sender: "user", content: "my question", client_turn_id: "turn-2" },
      { id: 3, sender: "llm", content: "ok" },
    ];
    act(() => sendTurn("7", { question: "my question" }));
    await waitFor(() => expect(getSnapshot("7").live).toBeNull());
    await waitFor(() => expect(queries).toHaveLength(1));
    expect(screen.queryByRole("button", { name: TAKE_BACK })).toBeNull();
    // The finished exchange is taken back from its answer (1.5.0).
    const deleteButton = await screen.findByRole("button", {
      name: "Delete this answer and put my message back in the composer",
    });
    expect(screen.getByText("ok").closest('[data-testid="message"]').contains(deleteButton)).toBe(
      true
    );
  });

  it("aborts, retracts by the turn id and restores the message with its images and documents", async () => {
    await renderPage();
    await startLive({
      question: "my question",
      images: [IMG_A, IMG_B],
      imagePaths: [PASTED_PATH, PICKED_PATH],
      attachments: ["/docs/report.pdf"],
    });
    const turnId = getSnapshot("7").live.turnId;
    fireEvent.change(box(), { target: { value: "typed meanwhile" } });

    fireEvent.click(screen.getByRole("button", { name: TAKE_BACK }));

    await waitFor(() => expect(box().value).toBe("my question\n\ntyped meanwhile"));
    expect(queries[0].signal.aborted).toBe(true);
    expect(retracts).toEqual([{ id: "7", turnId, method: "POST" }]);
    expect(queries[0].body.client_turn_id).toBe(turnId);
    expect(screen.getByText("report.pdf")).toBeTruthy();
    // The pasted image is saved again from its bytes (its file went with the
    // exchange); the one picked from disk keeps its path and is never saved.
    await waitFor(() => expect(savePasted).toHaveBeenCalledTimes(1));
    expect(savePasted).toHaveBeenCalledWith(IMG_A);
    expect(screen.getAllByRole("img")).toHaveLength(2);
    // The turn is gone from the thread and nothing else was posted.
    await waitFor(() => expect(getSnapshot("7").live).toBeNull());
    expect(getSnapshot("7").settled).toBeNull();
    expect(screen.queryByText("my question")).toBeNull();
    expect(queries).toHaveLength(1);
    expect(loggerMock.error).not.toHaveBeenCalled();
  });

  it("adds the queued messages after the taken-back one, in order, and sends none", async () => {
    await renderPage();
    await startLive({ question: "first" });
    act(() => sendTurn("7", { question: "second" }));
    act(() => sendTurn("7", { question: "third", attachments: ["/docs/third.txt"] }));
    expect(getSnapshot("7").queue).toHaveLength(2);

    fireEvent.click(screen.getByRole("button", { name: TAKE_BACK }));

    await waitFor(() => expect(box().value).toBe("first\n\nsecond\n\nthird"));
    expect(screen.getByText("third.txt")).toBeTruthy();
    expect(getSnapshot("7").queue).toHaveLength(0);
    await waitFor(() => expect(getSnapshot("7").status).toBe("idle"));
    expect(queries).toHaveLength(1);
    expect(retracts).toHaveLength(1);
  });

  it("keeps everything in the composer and says so when the backend refuses (409)", async () => {
    retractAnswer = async () => ({
      ok: false,
      status: 409,
      json: async () => ({ error: { detail: { reason: "not_last_turn" } } }),
    });
    await renderPage();
    await startLive({ question: "keep me" });

    fireEvent.click(screen.getByRole("button", { name: TAKE_BACK }));

    await waitFor(() => expect(box().value).toBe("keep me"));
    expect((await screen.findByRole("alert")).textContent).toMatch(/could not be confirmed/);
    expect(loggerMock.warn).toHaveBeenCalled();
    expect(loggerMock.error).not.toHaveBeenCalled();
  });

  it("keeps everything in the composer and says so when the request cannot be sent", async () => {
    retractAnswer = async () => {
      throw new Error("network down");
    };
    await renderPage();
    await startLive({ question: "keep me too" });

    fireEvent.click(screen.getByRole("button", { name: TAKE_BACK }));

    await waitFor(() => expect(box().value).toBe("keep me too"));
    expect(await screen.findByRole("alert")).toBeTruthy();
    expect(loggerMock.warn).toHaveBeenCalled();
  });
});

describe("Take back my message, translated", () => {
  it("has its label and its notice in the four languages", async () => {
    for (const lang of ["en", "fr", "es", "zh"]) {
      const chat = (await import(`../locales/${lang}/chat.json`)).default;
      expect(chat.message.takeBack, lang).toBeTruthy();
      expect(chat.message.takeBackFailed, lang).toBeTruthy();
    }
    const fr = (await import("../locales/fr/chat.json")).default;
    expect(fr.message.takeBack).toBe("Reprendre mon message");
  });
});

describe("Take back my message in the store", () => {
  it("does nothing when the conversation has no live turn", async () => {
    expect(await retract("7")).toBeNull();
    expect(retracts).toHaveLength(0);
  });

  it("is harmless while the title is still being written: the call is made, the title stops", async () => {
    conversationRows = [];
    let releaseTitle;
    tracedFetchMock.mockImplementation(async (url, options = {}) => {
      if (String(url).includes("generate_title")) {
        titles.push(String(url));
        return {
          ok: true,
          body: {
            getReader: () => ({
              read: () =>
                new Promise((resolve, reject) => {
                  releaseTitle = resolve;
                  options.signal.addEventListener("abort", () =>
                    reject(Object.assign(new Error("Aborted"), { name: "AbortError" }))
                  );
                }),
            }),
          },
        };
      }
      return routeFetch(url, options);
    });
    sendTurn("7", { question: "hello" });
    await waitFor(() => expect(titles).toHaveLength(1));
    await waitFor(() => expect(releaseTitle).toBeTypeOf("function"));

    const result = await retract("7");

    expect(result.user.question).toBe("hello");
    expect(result.failed).toBe(false);
    expect(retracts).toHaveLength(1);
    expect(queries).toHaveLength(0);
    expect(getSnapshot("7").live).toBeNull();
    expect(getSnapshot("7").titleDraft).toBeNull();
  });

  it("titles the next first message again once the take-back emptied the conversation", async () => {
    // The first message of the conversation: its title, then its question,
    // which the backend persists.
    conversationRows = [];
    queryStream = (signal) => {
      conversationRows = [{ id: 1, sender: "user", content: "one" }];
      return openStream(signal, { t: "answer", text: "Partial" });
    };
    let release;
    retractAnswer = () =>
      new Promise((resolve) => {
        release = () => {
          conversationRows = [];
          resolve({ ok: true, json: async () => ({ removed: true, title_reset: true }) });
        };
      });
    sendTurn("7", { question: "one" });
    await waitFor(() => expect(queries).toHaveLength(1));
    expect(titles).toHaveLength(1);
    const endedBefore = getSnapshot("7").endedSeq;

    const taking = retract("7");
    // A message sent while the request is in flight waits for its answer: it
    // would otherwise be read against the conversation as it still is.
    await waitFor(() => expect(retracts).toHaveLength(1));
    sendTurn("7", { question: "two" });
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 30));
    });
    expect(titles).toHaveLength(1);
    expect(queries).toHaveLength(1);

    release();
    const result = await taking;
    expect(result.failed).toBe(false);
    expect(getSnapshot("7").endedSeq).toBeGreaterThan(endedBefore);

    // The conversation is empty again: this is a first message, titled
    // before it is sent.
    await waitFor(() => expect(queries).toHaveLength(2));
    expect(titles).toHaveLength(2);
    const order = tracedFetchMock.mock.calls.map(([u]) => String(u));
    const lastTitle = order.map((u) => u.includes("generate_title")).lastIndexOf(true);
    const lastQuery = order.map((u) => u.includes("/query")).lastIndexOf(true);
    expect(lastTitle).toBeLessThan(lastQuery);
    stopTurn("7");
  });

  it("ignores a second take-back, and one aimed at another turn", async () => {
    sendTurn("7", { question: "one" });
    await waitFor(() => expect(queries).toHaveLength(1));
    const turnId = getSnapshot("7").live.turnId;

    expect(await retract("7", "not-this-turn")).toBeNull();
    expect(getSnapshot("7").live).not.toBeNull();
    expect(queries[0].signal.aborted).toBe(false);
    expect(retracts).toHaveLength(0);

    const [first, second] = await Promise.all([retract("7", turnId), retract("7", turnId)]);
    expect(first).not.toBeNull();
    expect(second).toBeNull();
    expect(retracts).toHaveLength(1);
  });

  it("keeps the thread's message, dimmed, while the request is in flight", async () => {
    let release;
    retractAnswer = () =>
      new Promise((resolve) => {
        release = () => resolve({ ok: true, json: async () => ({ removed: true }) });
      });
    await renderPage();
    await startLive({ question: "my question" });

    fireEvent.click(screen.getByRole("button", { name: TAKE_BACK }));

    expect(await screen.findByText("Taking back your message…")).toBeTruthy();
    expect(screen.getByText("my question")).toBeTruthy();
    expect(box().value).toBe("");
    await act(async () => release());
    await waitFor(() => expect(box().value).toBe("my question"));
    expect(screen.queryByText("Taking back your message…")).toBeNull();
  });

  it("double click on the action takes the message back once", async () => {
    await renderPage();
    await startLive({ question: "once" });
    const button = screen.getByRole("button", { name: TAKE_BACK });

    fireEvent.click(button);
    fireEvent.click(button);

    await waitFor(() => expect(box().value).toBe("once"));
    expect(retracts).toHaveLength(1);
  });

  it("keeps the pasted image's path when the backend removed nothing", async () => {
    retractAnswer = async () => ({
      ok: true,
      json: async () => ({ removed: false, title_reset: false }),
    });
    await renderPage();
    await startLive({ question: "q", images: [IMG_A], imagePaths: [PASTED_PATH] });

    fireEvent.click(screen.getByRole("button", { name: TAKE_BACK }));

    await waitFor(() => expect(box().value).toBe("q"));
    expect(savePasted).not.toHaveBeenCalled();
    expect(screen.getAllByRole("img")).toHaveLength(1);
  });

  it("keeps the queued messages' pasted paths: only the taken-back message's files went", async () => {
    await renderPage();
    await startLive({ question: "first" });
    act(() => sendTurn("7", { question: "second", images: [IMG_B], imagePaths: [PASTED_PATH] }));

    fireEvent.click(screen.getByRole("button", { name: TAKE_BACK }));

    await waitFor(() => expect(box().value).toBe("first\n\nsecond"));
    expect(savePasted).not.toHaveBeenCalled();
  });

  it("restores into the composer that is alive when the answer comes, after a remount", async () => {
    let release;
    retractAnswer = () =>
      new Promise((resolve) => {
        release = () => resolve({ ok: true, json: async () => ({ removed: true }) });
      });
    await renderPage();
    await startLive({ question: "keep me", images: [IMG_A], imagePaths: [PASTED_PATH] });
    fireEvent.click(screen.getByRole("button", { name: TAKE_BACK }));
    await waitFor(() => expect(retracts).toHaveLength(1));

    // The user leaves the page and comes back before the answer.
    cleanup();
    await renderPage();
    expect(box().value).toBe("");
    // The new composer has already read its draft: a keystroke now must not
    // be able to erase what is about to come back.
    fireEvent.change(box(), { target: { value: "typed meanwhile" } });

    await act(async () => release());

    await waitFor(() => expect(box().value).toBe("keep me\n\ntyped meanwhile"));
    fireEvent.change(box(), { target: { value: `${box().value}!` } });
    expect(box().value).toBe("keep me\n\ntyped meanwhile!");
    // The pasted image was saved again; no empty path was ever stored.
    expect(savePasted).toHaveBeenCalledWith(IMG_A);
  });

  it("restores when the page is gone altogether: the next composer takes it", async () => {
    let release;
    retractAnswer = () =>
      new Promise((resolve) => {
        release = () => resolve({ ok: true, json: async () => ({ removed: true }) });
      });
    await renderPage();
    await startLive({ question: "still here" });
    fireEvent.click(screen.getByRole("button", { name: TAKE_BACK }));
    await waitFor(() => expect(retracts).toHaveLength(1));
    cleanup();

    await act(async () => release());
    await act(async () => {});
    await renderPage();

    await waitFor(() => expect(box().value).toBe("still here"));
  });

  it("leaves the title alone when the conversation was not emptied", async () => {
    conversationRows = [{ id: 1, sender: "user", content: "earlier" }];
    sendTurn("7", { question: "two" });
    await waitFor(() => expect(queries).toHaveLength(1));
    await retract("7");
    sendTurn("7", { question: "three" });
    await waitFor(() => expect(queries).toHaveLength(2));
    expect(titles).toHaveLength(0);
    stopTurn("7");
  });
});
