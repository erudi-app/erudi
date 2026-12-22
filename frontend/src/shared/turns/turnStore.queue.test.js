// The chat queue (1.4.0): where a message sent during an answer waits, how
// it is mirrored to the backend so a restart keeps it, how it comes back
// into a composer, and what stops it.
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";

const { logMock, tracedFetchMock } = vi.hoisted(() => ({
  logMock: { log: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() },
  tracedFetchMock: vi.fn(),
}));
vi.mock("../../utils/logger", () => ({ createLogger: () => logMock, log: logMock }));
vi.mock("../../services/api/client", () => ({
  default: { get: vi.fn(async () => []) },
  tracedFetch: tracedFetchMock,
}));

import {
  configureTurnStore,
  dropConversation,
  getSnapshot,
  getStatuses,
  holdForBackendRestart,
  onTurnEnded,
  regenerate,
  resetTurnStore,
  reconcileQueue,
  resumeAfterBackendRestart,
  retract,
  send,
  stop,
  returnLastQueued,
  returnQueued,
  returnQueuedItem,
} from "./turnStore";
import { requestSlot } from "./engineSlot";
import { ERROR_SENTINEL } from "../../utils/messageContent";
import { resetComposerDrafts, takeRestores } from "../composerDrafts";
import { resetQueueSettle, settleQueuedMessages } from "./queueSettle";
import { createConversationAttentionSource } from "../attention/conversationAttentionSource";

const enc = new TextEncoder();

/** A streaming Response fed on demand; a pending read fails on abort. */
function controlledStream() {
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
  const read = () =>
    new Promise((resolve, reject) => {
      waiting = { resolve, reject };
      wake();
    });
  return {
    response: { ok: true, body: { getReader: () => ({ read }) } },
    push: (...events) => {
      events.forEach((e) =>
        chunks.push({ done: false, value: enc.encode(`${JSON.stringify(e)}\n`) })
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
    bindSignal: (signal) =>
      signal?.addEventListener("abort", () => {
        failure = Object.assign(new Error("Aborted"), { name: "AbortError" });
        wake();
      }),
  };
}

const json = (data, status = 200) => ({ ok: status < 400, status, json: async () => data });

const NOT_FIRST = {
  id: 7,
  name: "Named chat",
  ephemeral: false,
  messages: [{ id: 1, sender: "user", content: "earlier" }],
};

/**
 * Routes the store's requests. Each /query gets a fresh controlled stream,
 * kept in `streams[id]` (in order); `onMirror` answers the queue POSTs.
 */
function makeBackend({
  onMirror,
  onQuery,
  onDelete,
  onTitle,
  details = {},
  messages = {},
  queueRows = {},
} = {}) {
  const calls = [];
  const streams = {};
  const fetcher = vi.fn(async (url, options = {}) => {
    const u = String(url);
    const body = options.body ? JSON.parse(options.body) : undefined;
    calls.push({ url: u, method: options.method ?? "GET", body });
    let m;
    if ((m = u.match(/conversations\/(\w+)\/query$/))) {
      if (onQuery) {
        const answer = onQuery(m[1], body);
        if (answer) return answer;
      }
      const ctrl = controlledStream();
      ctrl.bindSignal(options.signal);
      (streams[m[1]] ??= []).push(ctrl);
      return ctrl.response;
    }
    if ((m = u.match(/conversations\/(\w+)\/queue$/))) {
      if ((options.method ?? "GET") === "GET") {
        return json(queueRows[m[1]] ?? []);
      }
      return onMirror ? onMirror(m[1], body) : json({ queue_id: body.queue_id }, 201);
    }
    if (u.match(/conversations\/queue\/[\w-]+$/)) {
      return onDelete ? onDelete(u) : json({ deleted: true });
    }
    if (u.match(/turns\/[\w-]+\/retract$/)) {
      return json({ removed: true, title_reset: false });
    }
    if ((m = u.match(/conversations\/(\w+)\/fetch_messages$/))) {
      const rows = messages[m[1]];
      if (rows instanceof Error) throw rows;
      return json(rows ?? []);
    }
    if ((m = u.match(/conversations\/(\w+)\/generate_title$/))) {
      if (onTitle) return onTitle(m[1], options);
      return { ok: false, status: 500 };
    }
    if ((m = u.match(/conversations\/(\w+)$/))) {
      return json(details[m[1]] ?? { ...NOT_FIRST, id: Number(m[1]) });
    }
    return json([]);
  });
  const of = (predicate) => calls.filter(predicate);
  return {
    fetcher,
    streams,
    calls,
    queries: (id) => of((c) => c.url.endsWith(`/${id}/query`)),
    mirrors: (id) => of((c) => c.method === "POST" && c.url.endsWith(`/${id}/queue`)),
    deletes: () => of((c) => c.method === "DELETE" && /conversations\/queue\//.test(c.url)),
    queueReads: (id) => of((c) => c.method === "GET" && c.url.endsWith(`/${id}/queue`)),
    stream: (id, n = 0) => streams[id]?.[n],
  };
}

const waitForQuery = async (backend, id, n = 1) =>
  vi.waitFor(() => expect(backend.queries(id)).toHaveLength(n));

beforeEach(() => {
  resetTurnStore();
  resetComposerDrafts();
  resetQueueSettle();
  vi.clearAllMocks();
});
afterEach(() => {
  resetTurnStore();
});

describe("where a sent message goes", () => {
  it("starts at once when nothing holds the engine, with no mirror and no notice", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    expect(send("7", { question: "hi" })).toBe("started");
    await waitForQuery(backend, "7");
    expect(backend.mirrors("7")).toHaveLength(0);
    expect(backend.queries("7")[0].body.queue_id).toBeUndefined();
    expect(getSnapshot("7").queueNotice).toBe(null);
  });

  it("queues here behind this conversation's answer, and says so", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "one" });
    await waitForQuery(backend, "7");
    expect(send("7", { question: "two" })).toBe("queuedHere");
    expect(getSnapshot("7").queueNotice).toMatchObject({ kind: "queuedHere" });
    expect(getSnapshot("7").queue.map((q) => q.user.content)).toEqual(["two"]);
  });

  it("queues behind another conversation, with its own sentence", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "a" });
    await waitForQuery(backend, "7");
    expect(send("9", { question: "b" })).toBe("queuedBehind");
    expect(getSnapshot("9").queueNotice).toMatchObject({ kind: "queuedBehind" });
    // The sidebar shows the waiting conversation as waiting.
    expect(getStatuses().get("9").status).toBe("queued");
  });

  it("queues behind the Arena when the Arena holds the engine", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    // SIMULATED: the slot is taken by hand as the Arena's store does
    // (`requestSlot("arena", "arena")` in arenaStore.js, feat/140-arena); an
    // integration test with the real Arena comes once both branches land.
    const releaseArena = await requestSlot("arena", "arena");
    expect(send("9", { question: "b" })).toBe("queuedBehindArena");
    expect(getSnapshot("9").queueNotice).toMatchObject({ kind: "queuedBehindArena" });
    expect(backend.queries("9")).toHaveLength(0);
    releaseArena();
    await waitForQuery(backend, "9");
  });

  it("says behind another conversation for a queue here with no answer of its own", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "a" });
    await waitForQuery(backend, "7");
    expect(send("9", { question: "first" })).toBe("queuedBehind");
    // 9 has a queued message but no answer being written: the second one
    // still waits behind conversation 7, and says so.
    expect(send("9", { question: "second" })).toBe("queuedBehind");
    expect(getSnapshot("9").queueNotice).toMatchObject({ kind: "queuedBehind" });
  });

  it("queues, mirrored, a message that waits on a take-back or a backend restart", async () => {
    let answerRetract;
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    const inner = backend.fetcher.getMockImplementation();
    backend.fetcher.mockImplementation((url, options) =>
      String(url).endsWith("/retract")
        ? new Promise((resolve) => {
            answerRetract = () => resolve(json({ removed: true }));
          })
        : inner(url, options)
    );
    const taking = retract("7", getSnapshot("7").live.turnId);
    await vi.waitFor(() => expect(getSnapshot("7").live).toBe(null));
    // The take-back's request is in flight: the next message waits for it.
    expect(send("7", { question: "after" })).toBe("queuedHere");
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(1));
    answerRetract();
    await taking;
    await waitForQuery(backend, "7", 2);

    backend.stream("7", 1).push({ t: "turn", user_message_id: 5 }, { t: "done" });
    backend.stream("7", 1).end();
    await vi.waitFor(() => expect(getSnapshot("7").live).toBe(null));
    // A backend restart: the message waits, says nothing yet, and is
    // mirrored once the backend is back.
    holdForBackendRestart();
    expect(send("9", { question: "during restart" })).toBe("waiting");
    expect(getSnapshot("9").queue).toHaveLength(1);
    expect(getSnapshot("9").queueNotice).toBe(null);
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(backend.mirrors("9")).toHaveLength(0);
    resumeAfterBackendRestart();
    await waitForQuery(backend, "9");
    expect(backend.mirrors("9")).toHaveLength(1);
    expect(backend.queries("9")[0].body.queue_id).toBe(backend.mirrors("9")[0].body.queue_id);
  });
});

describe("the mirror of a queued message", () => {
  it("is created before the message can be sent, and /query names it", async () => {
    let answerMirror;
    const backend = makeBackend({
      onMirror: (id, body) =>
        new Promise((resolve) => {
          answerMirror = () => resolve(json({ queue_id: body.queue_id }, 201));
        }),
    });
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "a" });
    await waitForQuery(backend, "7");
    send("9", {
      question: "b",
      imagePaths: ["/p.png", ""],
      attachments: ["/doc.pdf"],
    });
    await vi.waitFor(() => expect(backend.mirrors("9")).toHaveLength(1));
    const mirror = backend.mirrors("9")[0].body;
    expect(mirror).toEqual({
      queue_id: expect.stringMatching(/^[0-9a-f-]{36}$/),
      question: "b",
      // An image whose file could not be saved has no path to keep.
      image_paths: ["/p.png"],
      attachments: ["/doc.pdf"],
    });

    // A's answer ends: B holds the engine but waits for its mirror.
    backend.stream("7").push({ t: "done" });
    backend.stream("7").end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(backend.queries("9")).toHaveLength(0);

    answerMirror();
    await waitForQuery(backend, "9");
    expect(backend.queries("9")[0].body.queue_id).toBe(mirror.queue_id);
    // The query's own turn id is another name.
    expect(backend.queries("9")[0].body.client_turn_id).not.toBe(mirror.queue_id);
  });

  it("is named in the snapshot by its row's id, so the page can say which row it waits on", async () => {
    // The end-to-end suite waits for each queued message's row before it lets
    // the answer go (frontend/e2e/README.md, "The mirror wait").
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "a" });
    await waitForQuery(backend, "7");
    send("7", { question: "b" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(1));
    const [queued] = getSnapshot("7").queue;
    expect(queued.queueId).toBe(backend.mirrors("7")[0].body.queue_id);
    expect(queued.queueId).not.toBe(queued.turnId);
  });

  it("is never written for an ephemeral conversation", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "a" });
    await waitForQuery(backend, "7");
    send("9", { question: "b", ephemeral: true });
    backend.stream("7").push({ t: "done" });
    backend.stream("7").end();
    await waitForQuery(backend, "9");
    expect(backend.mirrors("9")).toHaveLength(0);
    expect(backend.queries("9")[0].body.queue_id).toBeUndefined();
  });

  it("keeps the message queued with one WARNING when it cannot be written", async () => {
    const backend = makeBackend({ onMirror: () => json({}, 500) });
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "a" });
    await waitForQuery(backend, "7");
    send("9", { question: "b" });
    await vi.waitFor(() => expect(logMock.warn).toHaveBeenCalledTimes(1));
    expect(getSnapshot("9").queue).toHaveLength(1);
    backend.stream("7").push({ t: "done" });
    backend.stream("7").end();
    await waitForQuery(backend, "9");
    expect(backend.queries("9")[0].body.queue_id).toBeUndefined();
    expect(logMock.error).not.toHaveBeenCalled();
  });

  it("is deleted when a queued message is pulled back, stopped, taken back or dropped", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    backend.stream("7").push({ t: "turn", user_message_id: 2 });
    await vi.waitFor(() => expect(getSnapshot("7").live.userMessageId).toBe(2));
    send("7", { question: "one" });
    send("7", { question: "two" });
    send("7", { question: "three", imagePaths: ["/i.png"], images: ["data:i"] });
    send("9", { question: "elsewhere" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(3));
    await vi.waitFor(() => expect(backend.mirrors("9")).toHaveLength(1));
    const idOf = (question) =>
      backend.mirrors("7").find((c) => c.body.question === question).body.queue_id;

    // A click on one queued message: it alone leaves the queue.
    const two = getSnapshot("7").queue[1];
    expect(returnQueuedItem("7", two.turnId)).toBe(true);
    expect(getSnapshot("7").queue.map((q) => q.user.content)).toEqual(["one", "three"]);
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(1));
    expect(backend.deletes()[0].url).toMatch(new RegExp(`/conversations/queue/${idOf("two")}$`));
    await vi.waitFor(() =>
      expect(takeRestores("7")).toEqual([
        { text: "two", images: [], imagePaths: [], attachments: [] },
      ])
    );

    // Arrow Up: the last one.
    expect(returnLastQueued("7")).toBe(true);
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(2));
    expect(backend.deletes()[1].url).toContain(idOf("three"));
    await vi.waitFor(() =>
      expect(takeRestores("7")).toEqual([
        { text: "three", images: ["data:i"], imagePaths: ["/i.png"], attachments: [] },
      ])
    );
    expect(returnQueuedItem("7", "no-such-turn")).toBe(false);

    // Dropping a conversation deletes its mirrors too.
    dropConversation("9");
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(3));
    expect(backend.deletes()[2].url).toContain(backend.mirrors("9")[0].body.queue_id);

    // Stop: the rest.
    expect(returnQueued("7")).toBe(1);
    stop("7");
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(4));
    expect(backend.deletes()[3].url).toContain(idOf("one"));
    await vi.waitFor(() => expect(takeRestores("7").map((r) => r.text)).toEqual(["one"]));
    expect(returnLastQueued("7")).toBe(false);
  });

  it("is deleted when the live message is taken back with others queued behind it", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    send("7", { question: "queued" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(1));
    const result = await retract("7", getSnapshot("7").live.turnId);
    expect(result.queued.map((item) => item.question)).toEqual(["queued"]);
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(1));
    expect(backend.deletes()[0].url).toContain(backend.mirrors("7")[0].body.queue_id);
  });

  it("is deleted when the backend refuses the message outright (it wrote nothing)", async () => {
    const backend = makeBackend({
      onQuery: (id, body) => (body.queue_id ? json({}, 500) : null),
    });
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "a" });
    await waitForQuery(backend, "7");
    send("7", { question: "refused" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(1));
    backend.stream("7").push({ t: "done" });
    backend.stream("7").end();
    await waitForQuery(backend, "7", 2);
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(1));
    expect(backend.deletes()[0].url).toContain(backend.mirrors("7")[0].body.queue_id);
  });

  it("is deleted once its POST answered, when the message left before", async () => {
    let answerMirror;
    const backend = makeBackend({
      onMirror: (id, body) =>
        new Promise((resolve) => {
          answerMirror = () => resolve(json({ queue_id: body.queue_id }, 201));
        }),
    });
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "a" });
    await waitForQuery(backend, "7");
    send("7", { question: "b" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(1));
    returnLastQueued("7");
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect(backend.deletes()).toHaveLength(0);
    answerMirror();
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(1));
  });
});

describe("a message leaving the queue: the backend decides whether it comes back", () => {
  // A queued message can slip into the answer being written (it is then a
  // message of the conversation). Its DELETE says which: `{deleted: true}`,
  // still queued, it comes back into the composer; `{deleted: false}`, it
  // slipped in, it stays in the conversation and nothing is said. A message
  // never written to the backend's queue comes back without asking.
  const backendWithSlipped = (slipped) => {
    const backend = makeBackend({
      onMirror: (id, body) =>
        body.question === "never mirrored" ? json({}, 500) : json({ queue_id: body.queue_id }, 201),
      onDelete: (url) => json({ deleted: !slipped.some((q) => url.endsWith(`/${q}`)) }),
    });
    configureTurnStore({ fetcher: backend.fetcher });
    return backend;
  };
  const queueIdOf = (backend, question) =>
    backend.mirrors("7").find((c) => c.body.question === question).body.queue_id;
  // The conversation answers (its question named), three messages queued.
  const liveWithQueue = async (backend, slipped) => {
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    backend.stream("7").push({ t: "turn", user_message_id: 2 });
    await vi.waitFor(() => expect(getSnapshot("7").live.userMessageId).toBe(2));
    send("7", { question: "still queued" });
    send("7", { question: "slipped in" });
    send("7", { question: "never mirrored" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(3));
    slipped.push(queueIdOf(backend, "slipped in"));
  };
  // Every restore that reaches the composer, gathered across reads.
  const restoredTo = (id, sink) => {
    sink.push(...takeRestores(id));
    return sink;
  };

  it("Stop gives back only what the backend deleted and what it never held, and says nothing", async () => {
    const slipped = [];
    const backend = backendWithSlipped(slipped);
    await liveWithQueue(backend, slipped);
    const noticeBefore = getSnapshot("7").queueNotice;

    expect(returnQueued("7")).toBe(3);
    stop("7");

    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(2));
    const restored = [];
    await vi.waitFor(() => expect(restoredTo("7", restored)).toHaveLength(1));
    expect(restored[0].text).toBe("still queued\n\nnever mirrored");
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(restoredTo("7", restored)).toHaveLength(1);
    // No notice: the message is simply in the conversation.
    expect(getSnapshot("7").queueNotice).toEqual(noticeBefore);
    expect(backend.queries("7")).toHaveLength(1);
  });

  it("a click or Arrow Up on a message that slipped in gives nothing back", async () => {
    const slipped = [];
    const backend = backendWithSlipped(slipped);
    await liveWithQueue(backend, slipped);
    const slippedTurn = getSnapshot("7").queue.find((q) => q.user.content === "slipped in");

    expect(returnQueuedItem("7", slippedTurn.turnId)).toBe(true);
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(1));
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(takeRestores("7")).toEqual([]);

    // Arrow Up: the last one was never mirrored, it comes back without a
    // DELETE; the one still queued comes back once the backend deleted it.
    expect(returnLastQueued("7")).toBe(true);
    const restored = [];
    await vi.waitFor(() => expect(restoredTo("7", restored)).toHaveLength(1));
    expect(returnLastQueued("7")).toBe(true);
    await vi.waitFor(() => expect(restoredTo("7", restored)).toHaveLength(2));
    expect(restored.map((r) => r.text)).toEqual(["never mirrored", "still queued"]);
    expect(backend.deletes()).toHaveLength(2);
  });

  it("a take-back gives back the live message, then every queued one: the retract removes what slipped in", async () => {
    // The backend's retract removes the live question and every row after
    // it: a message that slipped into that answer goes with it, so it comes
    // back like the others, in order.
    const slipped = [];
    const backend = backendWithSlipped(slipped);
    await liveWithQueue(backend, slipped);

    const result = await retract("7", getSnapshot("7").live.turnId);

    expect(result.user.question).toBe("live");
    expect(result.injected).toEqual([]);
    expect(result.queued.map((item) => item.question)).toEqual([
      "still queued",
      "slipped in",
      "never mirrored",
    ]);
    expect(backend.deletes()).toHaveLength(2);
  });

  it("a take-back gives back what slipped into the answer, after the live message and before the queue", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    backend.stream("7").push({ t: "turn", user_message_id: 2 });
    await vi.waitFor(() => expect(getSnapshot("7").live.userMessageId).toBe(2));
    send("7", { question: "slipped first", images: ["data:a"], imagePaths: ["/a.png"] });
    send("7", { question: "slipped second", attachments: ["/docs/b.pdf"] });
    send("7", { question: "still queued" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(3));
    const queueIdOfQuestion = (question) =>
      backend.mirrors("7").find((c) => c.body.question === question).body.queue_id;
    backend.stream("7").push({
      t: "user_injected",
      items: [
        { queue_id: queueIdOfQuestion("slipped first"), user_message_id: 3, content: "x" },
        { queue_id: queueIdOfQuestion("slipped second"), user_message_id: 4, content: "y" },
      ],
    });
    await vi.waitFor(() => expect(getSnapshot("7").live.injected).toHaveLength(2));

    const result = await retract("7", getSnapshot("7").live.turnId);

    expect(result.user.question).toBe("live");
    expect(result.injected).toEqual([
      { question: "slipped first", images: ["data:a"], imagePaths: ["/a.png"], attachments: [] },
      { question: "slipped second", images: [], imagePaths: [], attachments: ["/docs/b.pdf"] },
    ]);
    expect(result.queued.map((item) => item.question)).toEqual(["still queued"]);
  });

  it("a take-back is never held by a DELETE that does not answer: that message comes back later", async () => {
    let answerDelete = null;
    const backend = makeBackend({
      onDelete: () =>
        new Promise((resolve) => {
          answerDelete = () => resolve(json({ deleted: true }));
        }),
    });
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    backend.stream("7").push({ t: "turn", user_message_id: 2 });
    send("7", { question: "stuck" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(1));

    const result = await retract("7", getSnapshot("7").live.turnId);

    expect(result.queued).toEqual([]);
    expect(getSnapshot("7").retracting).toBe(null);
    // The conversation is free: the next message goes out.
    send("7", { question: "next" });
    await waitForQuery(backend, "7", 2);
    // The stuck DELETE answers at last: its message comes back then.
    answerDelete();
    const restored = [];
    await vi.waitFor(() => expect(restoredTo("7", restored)).toHaveLength(1));
    expect(restored[0].text).toBe("stuck");
  }, 10_000);

  it("a failed answer gives back only the queued messages the backend deleted", async () => {
    const slipped = [];
    const backend = backendWithSlipped(slipped);
    await liveWithQueue(backend, slipped);

    backend.stream("7").push({ t: "error", text: "[ERROR] boom" }, { t: "done" });
    backend.stream("7").end();

    const restored = [];
    await vi.waitFor(() => expect(restoredTo("7", restored)).toHaveLength(1));
    expect(restored[0].text).toBe("still queued\n\nnever mirrored");
    expect(backend.queries("7")).toHaveLength(1);
  });

  it("decides on reconnection when the backend could not answer the DELETE", async () => {
    const slipped = [];
    let reachable = false;
    const backend = makeBackend({
      onDelete: (url) => {
        if (!reachable) throw new TypeError("Failed to fetch");
        return json({ deleted: !slipped.some((q) => url.endsWith(`/${q}`)) });
      },
    });
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    backend.stream("7").push({ t: "turn", user_message_id: 2 });
    send("7", { question: "still queued" });
    send("7", { question: "slipped in" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(2));
    slipped.push(queueIdOf(backend, "slipped in"));

    returnQueued("7");
    stop("7");
    await vi.waitFor(() => expect(backend.deletes().length).toBeGreaterThanOrEqual(2));
    await new Promise((resolve) => setTimeout(resolve, 20));
    // Nothing is decided while the backend cannot say.
    expect(takeRestores("7")).toEqual([]);

    reachable = true;
    resumeAfterBackendRestart();
    // A late `false` may be the replay of a DELETE whose first answer was
    // lost after it committed: the message comes back all the same (a
    // duplicate the user can see beats a lost message).
    const restored = [];
    await vi.waitFor(() => expect(restoredTo("7", restored)).toHaveLength(1));
    expect(restored.map((r) => r.text)).toEqual(["still queued\n\nslipped in"]);
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(restoredTo("7", restored)).toHaveLength(1);
  });

  it("asks again on its own, backing off, when the backend is busy (503 DATABASE_BUSY)", async () => {
    let busy = true;
    const backend = makeBackend({
      onDelete: () =>
        busy
          ? json({ error: { code: "DATABASE_BUSY", message: "The database is busy" } }, 503)
          : json({ deleted: true }),
    });
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    send("7", { question: "pulled back" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(1));
    returnLastQueued("7");
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(1));
    busy = false;

    // No message is sent and no backend restart happens: the timer asks.
    const restored = [];
    await vi.waitFor(() => expect(restoredTo("7", restored)).toHaveLength(1), { timeout: 3000 });
    expect(restored[0].text).toBe("pulled back");
    expect(backend.queries("7")).toHaveLength(1);
  });

  it("runs one more replay pass for a DELETE that failed while a replay was running, before the next message", async () => {
    // A replay pass (the timer's) hangs on one row's DELETE. Meanwhile
    // another row's DELETE fails, after the pass took its list, and a message
    // is sent: its dispatch asks for a replay while that pass runs. The pass
    // must run once more, so the second row goes before the question.
    const failing = new Set();
    let holdReplay = null;
    const backend = makeBackend({
      onDelete: (url) => {
        const queueId = url.split("/").at(-1);
        if (failing.has(queueId)) {
          return json({}, 503);
        }
        if (holdReplay) {
          const hold = holdReplay;
          holdReplay = null;
          return hold.then(() => json({ deleted: true }));
        }
        return json({ deleted: true });
      },
    });
    configureTurnStore({ fetcher: backend.fetcher });
    const endAnswer = (n) => {
      backend.stream("7", n).push({ t: "done" });
      backend.stream("7", n).end();
    };
    // A first row left unanswered, a message taken out of the queue.
    send("7", { question: "A" });
    await waitForQuery(backend, "7");
    send("7", { question: "taken out" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(1));
    const takenId = backend.mirrors("7")[0].body.queue_id;
    failing.add(takenId);
    returnLastQueued("7");
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(1));
    // A second message, queued then sent, whose connection drops before its
    // question is written: its row is to be deleted too.
    send("7", { question: "B" });
    send("7", { question: "lost" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(3));
    const lostId = backend.mirrors("7")[2].body.queue_id;
    endAnswer(0);
    await waitForQuery(backend, "7", 2);
    endAnswer(1);
    await waitForQuery(backend, "7", 3);
    // The timer's replay of the first row starts, and hangs on its answer.
    let release;
    holdReplay = new Promise((resolve) => {
      release = resolve;
    });
    failing.delete(takenId);
    const before = backend.deletes().length;
    await vi.waitFor(() => expect(backend.deletes().length).toBe(before + 1), { timeout: 3000 });
    // While it hangs, the second row's DELETE fails.
    failing.add(lostId);
    backend.stream("7", 2).fail(new TypeError("network error"));
    await vi.waitFor(() =>
      expect(backend.deletes().filter((c) => c.url.endsWith(`/${lostId}`))).toHaveLength(1)
    );
    failing.delete(lostId);
    // A message is sent, then the hung replay answers.
    send("7", { question: "next" });
    await new Promise((resolve) => setTimeout(resolve, 20));
    release();

    await waitForQuery(backend, "7", 4);
    const lostDeletes = backend.deletes().filter((c) => c.url.endsWith(`/${lostId}`));
    expect(lostDeletes).toHaveLength(2);
    expect(backend.calls.indexOf(lostDeletes[1])).toBeLessThan(
      backend.calls.indexOf(backend.queries("7")[3])
    );
  }, 10_000);

  it("gives messages back in the order they left, whatever order their DELETEs answer in", async () => {
    let firstAnswered = false;
    let firstId = null;
    const backend = makeBackend({
      onDelete: (url) => {
        if (url.endsWith(`/${firstId}`) && !firstAnswered) {
          firstAnswered = true;
          throw new TypeError("Failed to fetch");
        }
        return json({ deleted: true });
      },
    });
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    send("7", { question: "A" });
    send("7", { question: "B" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(2));
    firstId = backend.mirrors("7")[0].body.queue_id;

    // A first (its DELETE gets no answer), then B (deleted at once).
    returnQueuedItem("7", getSnapshot("7").queue[0].turnId);
    returnQueuedItem("7", getSnapshot("7").queue[0].turnId);

    const restored = [];
    await vi.waitFor(() => expect(restoredTo("7", restored)).toHaveLength(2), { timeout: 3000 });
    expect(restored.map((r) => r.text)).toEqual(["A", "B"]);
  });
});

describe("a message leaving the queue: bounds, records and teardown", () => {
  const PASTED = "/data/pasted-images/p.png";
  const startLive = async (backend, options = {}) => {
    configureTurnStore({ fetcher: backend.fetcher, ...options });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    backend.stream("7").push({ t: "turn", user_message_id: 2 });
    await vi.waitFor(() => expect(getSnapshot("7").live.userMessageId).toBe(2));
  };
  const idOf = (backend, question) =>
    backend.mirrors("7").find((c) => c.body.question === question).body.queue_id;
  const restoredTo = (id, sink) => {
    sink.push(...takeRestores(id));
    return sink;
  };

  it("a take-back drops the pasted images of a queued message that slipped into its answer", async () => {
    // The retract deleted the pasted images of every question it removed:
    // a message that slipped in comes back with an empty path, saved again
    // from its bytes; a message still queued keeps its file.
    const slipped = [];
    const backend = makeBackend({
      onDelete: (url) => json({ deleted: !slipped.some((q) => url.endsWith(`/${q}`)) }),
    });
    await startLive(backend);
    send("7", { question: "slipped in", images: ["data:p"], imagePaths: [PASTED] });
    send("7", { question: "still queued", images: ["data:q"], imagePaths: [PASTED] });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(2));
    slipped.push(idOf(backend, "slipped in"));

    const result = await retract("7", getSnapshot("7").live.turnId);

    expect(result.removed).toBe(true);
    expect(result.queued).toEqual([
      { question: "slipped in", images: ["data:p"], imagePaths: [""], attachments: [] },
      { question: "still queued", images: ["data:q"], imagePaths: [PASTED], attachments: [] },
    ]);
  });

  it("keeps the whole record of a message taken out that then slipped in, and gives it back once", async () => {
    let deleteAnswer = "fail";
    const backend = makeBackend({
      onDelete: () => {
        if (deleteAnswer === "fail") throw new TypeError("Failed to fetch");
        return json({ deleted: false });
      },
    });
    await startLive(backend);
    send("7", {
      question: "taken out",
      images: ["data:t"],
      imagePaths: [PASTED],
      attachments: ["/docs/t.pdf"],
    });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(1));
    const queueId = idOf(backend, "taken out");
    returnLastQueued("7");
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(1));
    // It had slipped in before its DELETE reached the backend.
    backend.stream("7").push({
      t: "user_injected",
      items: [{ queue_id: queueId, user_message_id: 3, content: "taken out" }],
    });
    await vi.waitFor(() => expect(getSnapshot("7").live.injected).toHaveLength(1));
    expect(getSnapshot("7").live.injected[0].user).toMatchObject({
      images: ["data:t"],
      attachmentNames: ["t.pdf"],
    });

    const result = await retract("7", getSnapshot("7").live.turnId);

    expect(result.injected).toEqual([
      { question: "taken out", images: ["data:t"], imagePaths: [""], attachments: ["/docs/t.pdf"] },
    ]);
    // Its late DELETE answer never gives it back a second time.
    deleteAnswer = "gone";
    await vi.waitFor(() => expect(backend.deletes().length).toBeGreaterThanOrEqual(2), {
      timeout: 3000,
    });
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(takeRestores("7")).toEqual([]);
  });

  it("reads the documents and images of a message it never held from the event's content", async () => {
    const backend = makeBackend();
    await startLive(backend);
    backend.stream("7").push({
      t: "user_injected",
      items: [
        {
          queue_id: "4c1d0c8e-8e4e-4b9a-9d36-3f0f2a8a1b11",
          user_message_id: 3,
          content: "Look at this [file_path:/docs/x.pdf]",
        },
      ],
    });
    await vi.waitFor(() => expect(getSnapshot("7").live.injected).toHaveLength(1));

    const result = await retract("7", getSnapshot("7").live.turnId);

    expect(result.injected).toEqual([
      { question: "Look at this", images: [], imagePaths: [], attachments: ["/docs/x.pdf"] },
    ]);
  });

  it("gives up waiting on a DELETE that hangs: it counts as no answer, and the next message goes", async () => {
    let hang = true;
    const backend = makeBackend({
      onDelete: () => (hang ? new Promise(() => {}) : json({ deleted: true })),
    });
    // The fetcher honours the request's signal, as fetch does.
    const fetcher = (url, options = {}) =>
      String(url).includes("/conversations/queue/") && options.method === "DELETE"
        ? Promise.race([
            backend.fetcher(url, options),
            new Promise((_, reject) =>
              options.signal?.addEventListener("abort", () =>
                reject(Object.assign(new Error("Aborted"), { name: "AbortError" }))
              )
            ),
          ])
        : backend.fetcher(url, options);
    configureTurnStore({ fetcher, deleteTimeoutMs: 100 });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    send("7", { question: "pulled back" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(1));
    returnLastQueued("7");
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(1));

    // The answer ends and a message is sent: it is not held by the DELETE.
    backend.stream("7").push({ t: "done" });
    backend.stream("7").end();
    send("7", { question: "next" });
    await waitForQuery(backend, "7", 2);

    hang = false;
    const restored = [];
    await vi.waitFor(() => expect(restoredTo("7", restored)).toHaveLength(1), { timeout: 3000 });
    expect(restored[0].text).toBe("pulled back");
  });

  it("gives a message back, with one WARNING, after a bounded time of DELETEs that keep failing", async () => {
    const backend = makeBackend({ onDelete: () => json({}, 503) });
    await startLive(backend, { replayGiveUpMs: 600 });
    send("7", { question: "pulled back" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(1));
    returnLastQueued("7");

    const restored = [];
    await vi.waitFor(() => expect(restoredTo("7", restored)).toHaveLength(1), { timeout: 3000 });
    expect(restored[0].text).toBe("pulled back");
    const giveUps = logMock.warn.mock.calls.filter(([message]) => /given back/.test(message));
    expect(giveUps).toHaveLength(1);
    // Its entry is dropped: it is not asked for again.
    const asked = backend.deletes().length;
    await new Promise((resolve) => setTimeout(resolve, 700));
    expect(backend.deletes()).toHaveLength(asked);
  });

  it("gives nothing back into a conversation dropped meanwhile", async () => {
    let up = false;
    const backend = makeBackend({
      onDelete: () => {
        if (!up) throw new TypeError("Failed to fetch");
        return json({ deleted: true });
      },
    });
    await startLive(backend);
    send("7", { question: "pulled back" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(1));
    returnLastQueued("7");
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(1));

    dropConversation("7");
    up = true;
    resumeAfterBackendRestart();
    await vi.waitFor(() => expect(backend.deletes().length).toBeGreaterThanOrEqual(2));
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(takeRestores("7")).toEqual([]);
  });

  it("leaves nothing of a replay in flight to the next store after a reset", async () => {
    let release;
    let hold = null;
    const backend = makeBackend({
      onDelete: () => {
        if (hold) return hold.then(() => json({}, 503));
        return json({}, 503);
      },
    });
    await startLive(backend);
    send("7", { question: "pulled back" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(1));
    const oldId = idOf(backend, "pulled back");
    returnLastQueued("7");
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(1));
    hold = new Promise((resolve) => {
      release = resolve;
    });
    // The timer's replay is in flight when the store is reset.
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(2), { timeout: 3000 });
    resetTurnStore();
    resetComposerDrafts();
    const next = makeBackend();
    configureTurnStore({ fetcher: next.fetcher });
    release();
    await new Promise((resolve) => setTimeout(resolve, 20));

    send("9", { question: "fresh" });
    await waitForQuery(next, "9");
    await new Promise((resolve) => setTimeout(resolve, 600));
    expect(next.deletes().filter((c) => c.url.endsWith(`/${oldId}`))).toEqual([]);
    expect(takeRestores("7")).toEqual([]);
  });
});

describe("a queued message that slips into the answer (user_injected)", () => {
  // The backend sends a queued message into the answer being written, at a
  // tool boundary, and says so on the turn's stream once it is committed:
  // `{"t": "user_injected", "items": [{queue_id, user_message_id, content,
  // notices}]}`. The message is then an ordinary message of the conversation.
  const liveWithTwoQueued = async (backend) => {
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    backend.stream("7").push({ t: "turn", user_message_id: 2 });
    await vi.waitFor(() => expect(getSnapshot("7").live.userMessageId).toBe(2));
    send("7", { question: "slips in", images: ["data:s"], imagePaths: ["/s.png"] });
    send("7", { question: "stays queued" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(2));
    return backend.mirrors("7")[0].body.queue_id;
  };

  it("leaves the queue for the live turn, above its answer, with its notices; it is never sent", async () => {
    const backend = makeBackend();
    const queueId = await liveWithTwoQueued(backend);

    backend.stream("7").push({
      t: "user_injected",
      items: [
        {
          queue_id: queueId,
          user_message_id: 3,
          content: "slips in",
          notices: [{ kind: "images_ignored", params: {} }],
        },
      ],
    });

    await vi.waitFor(() => expect(getSnapshot("7").live.injected).toHaveLength(1));
    const snapshot = getSnapshot("7");
    expect(snapshot.live.injected[0]).toMatchObject({
      queueId,
      userMessageId: 3,
      user: { content: "slips in", images: ["data:s"] },
      notices: [{ kind: "images_ignored", params: {} }],
    });
    expect(snapshot.queue.map((q) => q.user.content)).toEqual(["stays queued"]);
    // The model has not spoken yet: the typing indicator goes on.
    expect(snapshot.status).toBe("waiting");

    backend.stream("7").push({ t: "answer", text: "Both answered" });
    backend.stream("7").push({ t: "done", user_message_id: 2, assistant_message_id: 4 });
    backend.stream("7").end();
    await waitForQuery(backend, "7", 2);
    // The next turn is the message still queued; the slipped one is never
    // sent again, and its row (consumed by the backend) is never deleted.
    expect(backend.queries("7")[1].body.question).toBe("stays queued");
    expect(backend.deletes()).toHaveLength(0);
    expect(getSnapshot("7").settled.injected).toEqual([
      expect.objectContaining({ userMessageId: 3, queueId }),
    ]);
  });

  it("shows a message the window no longer holds from the event's content, once", async () => {
    const backend = makeBackend();
    await liveWithTwoQueued(backend);
    const event = {
      t: "user_injected",
      items: [
        {
          queue_id: "4c1d0c8e-8e4e-4b9a-9d36-3f0f2a8a1b11",
          user_message_id: 5,
          content: "from elsewhere",
          notices: ["some_future_code"],
        },
      ],
    };

    backend.stream("7").push(event, event);

    await vi.waitFor(() => expect(getSnapshot("7").live.injected).toHaveLength(1));
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect(getSnapshot("7").live.injected).toEqual([
      expect.objectContaining({
        userMessageId: 5,
        user: expect.objectContaining({ content: "from elsewhere", images: [] }),
        notices: [{ kind: "some_future_code", params: {} }],
      }),
    ]);
    expect(getSnapshot("7").queue).toHaveLength(2);
  });

  it("is absent from a turn without the event: the queue goes on as before", async () => {
    const backend = makeBackend();
    await liveWithTwoQueued(backend);
    expect(getSnapshot("7").live.injected).toEqual([]);

    backend.stream("7").push({ t: "done", user_message_id: 2, assistant_message_id: 3 });
    backend.stream("7").end();
    await waitForQuery(backend, "7", 2);
    expect(backend.queries("7")[1].body.question).toBe("slips in");
    expect(getSnapshot("7").queue.map((q) => q.user.content)).toEqual(["stays queued"]);
  });
});

describe("queue rows the window does not know", () => {
  // A row of the backend's queue no message of this window names (a settle
  // that failed for its conversation left it there): it is adopted, shown as
  // a waiting message, and sent in its turn with its queue_id, like any other.
  const ORPHAN = {
    queue_id: "0b6f2f5e-2a43-4f7e-9a51-7c3d2b1e9f00",
    conversation_id: 7,
    position: 1,
    question: "left behind",
    image_paths: null,
    attachments: ["/docs/a.pdf"],
  };
  const holdEngineElsewhere = async (backend) => {
    send("9", { question: "elsewhere" });
    await waitForQuery(backend, "9");
  };

  it("are adopted when the conversation opens, shown as waiting, then sent with their queue_id", async () => {
    const backend = makeBackend({ queueRows: { 7: [ORPHAN] } });
    configureTurnStore({ fetcher: backend.fetcher });
    await holdEngineElsewhere(backend);

    await reconcileQueue("7");

    expect(getSnapshot("7").queue).toEqual([
      expect.objectContaining({
        queueId: ORPHAN.queue_id,
        user: expect.objectContaining({ content: "left behind", attachmentNames: ["a.pdf"] }),
      }),
    ]);
    // Already in the backend's queue: never written again.
    expect(backend.mirrors("7")).toHaveLength(0);

    backend.stream("9").push({ t: "done" });
    backend.stream("9").end();
    await waitForQuery(backend, "7");
    expect(backend.queries("7")[0].body).toMatchObject({
      question: "left behind",
      attachments: ["/docs/a.pdf"],
      queue_id: ORPHAN.queue_id,
    });
  });

  it("are read again at the start of every turn of the conversation", async () => {
    const rows = { 7: [] };
    const backend = makeBackend({ queueRows: rows });
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "first" });
    await waitForQuery(backend, "7");
    await vi.waitFor(() => expect(backend.queueReads("7")).toHaveLength(1));
    expect(getSnapshot("7").queue).toHaveLength(0);

    rows[7] = [ORPHAN];
    backend.stream("7").push({ t: "turn", user_message_id: 2 }, { t: "done" });
    backend.stream("7").end();
    await vi.waitFor(() => expect(getSnapshot("7").live).toBe(null));
    send("7", { question: "second" });
    await waitForQuery(backend, "7", 2);
    await vi.waitFor(() => expect(backend.queueReads("7")).toHaveLength(2));
    await vi.waitFor(() =>
      expect(getSnapshot("7").queue.map((q) => q.queueId)).toEqual([ORPHAN.queue_id])
    );
  });

  it("never duplicate a message the window already holds, nor adopt one twice", async () => {
    const rows = { 7: [] };
    const backend = makeBackend({ queueRows: rows });
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    send("7", { question: "mine" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(1));
    const mine = backend.mirrors("7")[0].body;
    rows[7] = [
      { ...ORPHAN, queue_id: mine.queue_id, question: "mine" },
      { ...ORPHAN, position: 2 },
    ];

    await Promise.all([reconcileQueue("7"), reconcileQueue("7")]);
    await reconcileQueue("7");

    expect(getSnapshot("7").queue.map((q) => q.user.content)).toEqual(["mine", "left behind"]);
  });

  it("are never read for a conversation that was dropped, nor bring it back", async () => {
    const backend = makeBackend({ queueRows: { 7: [ORPHAN] } });
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    await vi.waitFor(() => expect(backend.queueReads("7")).toHaveLength(1));
    dropConversation("7");

    await reconcileQueue("7");

    expect(backend.queueReads("7")).toHaveLength(1);
    expect(getStatuses().has("7")).toBe(false);
    expect(getSnapshot("7").queue).toHaveLength(0);
  });

  it("never adopt a message the window took out of the queue", async () => {
    // Its row is still listed (its DELETE is on its way, or failed): it is no
    // longer in the window's queue, yet the window named it.
    const rows = { 7: [] };
    const backend = makeBackend({
      queueRows: rows,
      onDelete: () => {
        throw new TypeError("Failed to fetch");
      },
    });
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    send("7", { question: "taken out" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(1));
    rows[7] = [
      { ...ORPHAN, queue_id: backend.mirrors("7")[0].body.queue_id, question: "taken out" },
    ];
    returnLastQueued("7");
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(1));

    await reconcileQueue("7");

    expect(getSnapshot("7").queue).toHaveLength(0);
  });
});

describe("a queued message whose turn ends before its question is written", () => {
  const LOST = {
    text: "queued",
    images: ["data:q"],
    imagePaths: ["/q.png"],
    attachments: [{ name: "q.pdf", path: "/docs/q.pdf" }],
  };

  // Queue one mirrored message in 9 behind 7's answer, then let it start.
  const startQueuedTurn = async (backend) => {
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "a" });
    await waitForQuery(backend, "7");
    send("9", {
      question: "queued",
      imagePaths: ["/q.png"],
      images: ["data:q"],
      attachments: ["/docs/q.pdf"],
    });
    await vi.waitFor(() => expect(backend.mirrors("9")).toHaveLength(1));
    backend.stream("7").push({ t: "turn", user_message_id: 2 }, { t: "done" });
    backend.stream("7").end();
    return backend.mirrors("9")[0].body.queue_id;
  };

  it("has its mirror deleted when the connection drops before the backend names it", async () => {
    const backend = makeBackend();
    const queueId = await startQueuedTurn(backend);
    await waitForQuery(backend, "9");
    backend.stream("9").fail(new TypeError("network error"));
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(1));
    expect(backend.deletes()[0].url).toContain(queueId);
    // Never lost: the message comes back into its composer, with its files.
    expect(takeRestores("9")).toEqual([LOST]);
  });

  it("has its mirror deleted when the stream refuses its turn id", async () => {
    const backend = makeBackend();
    const queueId = await startQueuedTurn(backend);
    await waitForQuery(backend, "9");
    backend
      .stream("9")
      .push({ t: "error", text: "[ERROR] x", refused: "turn_id_reused" }, { t: "done" });
    backend.stream("9").end();
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(1));
    expect(backend.deletes()[0].url).toContain(queueId);
    expect(takeRestores("9")).toEqual([LOST]);
  });

  it("has its mirror deleted when it is taken back while its title is written", async () => {
    let titleSignal;
    const backend = makeBackend({
      details: { 9: { id: 9, name: "New Conversation", ephemeral: false, messages: [] } },
      onTitle: (id, options) => {
        titleSignal = options.signal;
        const ctrl = controlledStream();
        ctrl.bindSignal(options.signal);
        return ctrl.response;
      },
    });
    const queueId = await startQueuedTurn(backend);
    await vi.waitFor(() => expect(titleSignal).toBeDefined());
    await retract("9", getSnapshot("9").live.turnId);
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(1));
    expect(backend.deletes()[0].url).toContain(queueId);
    expect(backend.queries("9")).toHaveLength(0);
    // The take-back hands the message to the page, which restores it: the
    // store adds no second copy.
    expect(takeRestores("9")).toEqual([]);
  });

  it("comes back first, followed by the messages queued behind it, when the connection drops", async () => {
    const backend = makeBackend();
    await startQueuedTurn(backend);
    send("9", { question: "behind" });
    await waitForQuery(backend, "9");
    backend.stream("9").fail(new TypeError("network error"));
    await vi.waitFor(() => expect(getSnapshot("9").live).toBe(null));
    expect(takeRestores("9")).toEqual([{ ...LOST, text: "queued\n\nbehind" }]);
  });

  it("is saved as interrupted, not given back, when the user stops it before the backend names it", async () => {
    const backend = makeBackend();
    await startQueuedTurn(backend);
    await waitForQuery(backend, "9");
    stop("9");
    // The message still goes out; the backend names it, and the turn ends.
    backend.stream("9").push({ t: "turn", user_message_id: 6 });
    await vi.waitFor(() => expect(getSnapshot("9").live).toBe(null));
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(takeRestores("9")).toEqual([]);
    expect(backend.deletes()).toHaveLength(0);
  });

  it("has its mirror deleted once the backend is back when a restart cut it", async () => {
    const backend = makeBackend();
    const queueId = await startQueuedTurn(backend);
    await waitForQuery(backend, "9");
    holdForBackendRestart();
    backend.stream("9").fail(new TypeError("network error"));
    await vi.waitFor(() => expect(getSnapshot("9").live).toBe(null));
    await new Promise((resolve) => setTimeout(resolve, 20));
    // Nothing is asked of a backend that is restarting.
    expect(backend.deletes()).toHaveLength(0);
    // The restart is no failure of the queue, but the message it cut comes
    // back into its composer.
    expect(takeRestores("9")).toEqual([LOST]);
    resumeAfterBackendRestart();
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(1));
    expect(backend.deletes()[0].url).toContain(queueId);
  });

  it("keeps its mirror's row when the backend named it (the question was written)", async () => {
    const backend = makeBackend();
    await startQueuedTurn(backend);
    await waitForQuery(backend, "9");
    backend.stream("9").push({ t: "turn", user_message_id: 4 });
    await vi.waitFor(() => expect(getSnapshot("9").live.userMessageId).toBe(4));
    backend.stream("9").fail(new TypeError("network error"));
    await vi.waitFor(() => expect(getSnapshot("9").live).toBe(null));
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(backend.deletes()).toHaveLength(0);
    // Its question was saved: nothing comes back.
    expect(takeRestores("9")).toEqual([]);
  });
});

describe("a mirror delete that fails", () => {
  it("is retried once the backend is ready, and before the next message is sent", async () => {
    let deleteUp = false;
    const backend = makeBackend({
      onDelete: () => {
        if (!deleteUp) throw new TypeError("Failed to fetch");
        return json({ deleted: true });
      },
    });
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "a" });
    await waitForQuery(backend, "7");
    send("7", { question: "pulled back" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(1));
    returnLastQueued("7");
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(1));
    await vi.waitFor(() => expect(logMock.warn).toHaveBeenCalledTimes(1));

    // The backend crashed: the Restart button holds the queue, nothing is
    // asked while the backend restarts, and the row goes once it is ready.
    holdForBackendRestart();
    send("9", { question: "while restarting" });
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(backend.deletes()).toHaveLength(1);
    deleteUp = true;
    resumeAfterBackendRestart();
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(2));

    // Once deleted, it is never asked again.
    resumeAfterBackendRestart();
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(backend.deletes()).toHaveLength(2);
  });

  it("is retried before a message is sent", async () => {
    let deleteUp = false;
    const backend = makeBackend({
      onDelete: () => (deleteUp ? json({ deleted: true }) : json({}, 503)),
    });
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "a" });
    await waitForQuery(backend, "7");
    send("7", { question: "pulled back" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(1));
    returnLastQueued("7");
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(1));
    deleteUp = true;
    send("7", { question: "next" });
    backend.stream("7").push({ t: "done" });
    backend.stream("7").end();
    await waitForQuery(backend, "7", 2);
    expect(backend.deletes()).toHaveLength(2);
    // The retry went out before the next question.
    expect(backend.calls.indexOf(backend.deletes()[1])).toBeLessThan(
      backend.calls.indexOf(backend.queries("7")[1])
    );
  });
});

describe("the mirror writes of one conversation", () => {
  it("go one after the other, so the backend keeps the order they were sent in", async () => {
    const answers = [];
    const backend = makeBackend({
      onMirror: (id, body) =>
        new Promise((resolve) => {
          answers.push(() => resolve(json({ queue_id: body.queue_id }, 201)));
        }),
    });
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "a" });
    await waitForQuery(backend, "7");
    send("7", { question: "one" });
    send("7", { question: "two" });
    send("7", { question: "three" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(1));
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect(backend.mirrors("7")).toHaveLength(1);
    answers[0]();
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(2));
    answers[1]();
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(3));
    expect(backend.mirrors("7").map((c) => c.body.question)).toEqual(["one", "two", "three"]);
  });
});

describe("a failed answer stops the queue", () => {
  it("returns this conversation's queued messages to its composer, in order; others go on", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    send("7", { question: "two", imagePaths: ["/two.png"], images: ["data:two"] });
    send("9", { question: "elsewhere" });
    send("7", { question: "three", attachments: ["/docs/a.pdf"] });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(2));

    backend
      .stream("7")
      .push({ t: "turn", user_message_id: 2 }, { t: "error", text: "[ERROR] boom" }, { t: "done" });
    backend.stream("7").end();

    await waitForQuery(backend, "9");
    // Nothing of 7's queue was sent, and its composer gets it back.
    expect(backend.queries("7")).toHaveLength(1);
    expect(getSnapshot("7").queue).toHaveLength(0);
    expect(takeRestores("7")).toEqual([
      {
        text: "two\n\nthree",
        images: ["data:two"],
        imagePaths: ["/two.png"],
        attachments: [{ name: "a.pdf", path: "/docs/a.pdf" }],
      },
    ]);
    await vi.waitFor(() => expect(backend.deletes()).toHaveLength(2));
    expect(takeRestores("9")).toEqual([]);
  });

  it("returns every conversation's queue to its own composer when the model cannot run", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    send("9", { question: "nine" });
    send("7", { question: "seven" });
    send("12", { question: "twelve" });
    backend
      .stream("7")
      .push(
        { t: "turn", user_message_id: 2 },
        { t: "error", text: "[ERROR] gpu", code: "cuda_arch_unsupported" },
        { t: "done" }
      );
    backend.stream("7").end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(backend.queries("9")).toHaveLength(0);
    expect(backend.queries("12")).toHaveLength(0);
    expect(takeRestores("7").map((r) => r.text)).toEqual(["seven"]);
    expect(takeRestores("9").map((r) => r.text)).toEqual(["nine"]);
    expect(takeRestores("12").map((r) => r.text)).toEqual(["twelve"]);
    expect(getStatuses().get("9").status).toBe("idle");
  });

  it("returns nothing on a stop: the user's abort is no failure", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    backend.stream("7").push({ t: "turn", user_message_id: 2 });
    await vi.waitFor(() => expect(getSnapshot("7").live.userMessageId).toBe(2));
    send("9", { question: "nine" });
    stop("7");
    await waitForQuery(backend, "9");
    expect(takeRestores("9")).toEqual([]);
  });
});

describe("a queued message the backend no longer holds", () => {
  const goneEvent = {
    t: "error",
    text: "[ERROR] This queued message was already sent or put back in the conversation.",
    refused: "queue_item_gone",
  };

  it("leaves the thread with a notice when the stream refuses it, and the queue goes on", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    send("7", { question: "gone" });
    send("7", { question: "next" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(2));
    backend.stream("7", 0).push({ t: "turn", user_message_id: 2 }, { t: "done" });
    backend.stream("7", 0).end();
    await waitForQuery(backend, "7", 2);
    backend.stream("7", 1).push(goneEvent, { t: "done" });
    backend.stream("7", 1).end();

    await waitForQuery(backend, "7", 3);
    const snapshot = getSnapshot("7");
    expect(snapshot.queueNotice).toMatchObject({ kind: "gone" });
    expect(snapshot.live.user.content).toBe("next");
    // No red bubble of its own: the page reads the rows again instead.
    expect(snapshot.settled?.user.content).not.toBe("gone");
    expect(snapshot.endedSeq).toBe(2);
    expect(takeRestores("7")).toEqual([]);
    expect(logMock.error).not.toHaveBeenCalled();
  });

  it("does the same when the endpoint refuses it with a 409", async () => {
    const backend = makeBackend({
      onQuery: (id, body) =>
        body.queue_id
          ? {
              ok: false,
              status: 409,
              json: async () => ({ error: { detail: { reason: "queue_item_gone" } } }),
            }
          : null,
    });
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    send("7", { question: "gone" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(1));
    backend.stream("7", 0).push({ t: "done" });
    backend.stream("7", 0).end();
    await waitForQuery(backend, "7", 2);
    await vi.waitFor(() => expect(getSnapshot("7").queueNotice).toMatchObject({ kind: "gone" }));
    expect(getSnapshot("7").live).toBe(null);
    expect(getSnapshot("7").settled?.user.content).not.toBe("gone");
    expect(logMock.error).not.toHaveBeenCalled();
  });
});

describe("a backend restarted while the window stays open", () => {
  it("keeps the queue: only the cut message comes back, the rest waits for the backend", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    send("7", { question: "two" });
    send("9", { question: "nine" });
    await vi.waitFor(() => expect(backend.mirrors("9")).toHaveLength(1));

    // The engine switch: the queue is held, then the backend goes and the
    // live answer's connection with it.
    holdForBackendRestart();
    backend.stream("7").fail(new TypeError("network error"));
    await vi.waitFor(() => expect(getSnapshot("7").live).toBe(null));
    await new Promise((resolve) => setTimeout(resolve, 20));
    // The answer cut before its question was written comes back into the
    // composer; the queue behind it stays queued.
    expect(takeRestores("7").map((content) => content.text)).toEqual(["live"]);
    expect(getSnapshot("7").queue.map((q) => q.user.content)).toEqual(["two"]);
    expect(backend.queries("7")).toHaveLength(1);

    // The new backend is ready: the queue goes on, in order.
    resumeAfterBackendRestart();
    await waitForQuery(backend, "7", 2);
    expect(backend.queries("7")[1].body.question).toBe("two");
    expect(backend.queries("9")).toHaveLength(0);
  });

  // The engine switch: the backend goes before it could end the stream that
  // had named its question (row 2) and written half an answer.
  const cutByRestart = async (backend) => {
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    backend
      .stream("7")
      .push({ t: "turn", user_message_id: 2 }, { t: "answer", text: "Half an answer" });
    await vi.waitFor(() => expect(getSnapshot("7").live?.assistant.content).toBe("Half an answer"));
    holdForBackendRestart();
    backend.stream("7").fail(new TypeError("network error"));
    await vi.waitFor(() => expect(getSnapshot("7").live).toBe(null));
  };
  const SAVED = [
    { id: 2, sender: "user", content: "live" },
    { id: 3, sender: "llm", content: "Half an answer" },
  ];

  it("keeps an answer the restart cut as interrupted when the backend saved it", async () => {
    const backend = makeBackend({ messages: { 7: SAVED } });
    await cutByRestart(backend);

    // What streamed stays, as a Stop leaves it: no red line, no failure in
    // the sidebar, and the question does not come back into the composer.
    const { settled } = getSnapshot("7");
    expect(settled.assistant.content).toBe("Half an answer");
    expect(settled.completed).toBe(false);
    expect(settled.userMessageId).toBe(2);
    expect(takeRestores("7")).toEqual([]);

    // The new backend is ready: its rows hold the answer, so it stays so.
    resumeAfterBackendRestart();
    await vi.waitFor(() =>
      expect(backend.calls.some((c) => c.url.endsWith("/7/fetch_messages"))).toBe(true)
    );
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(getSnapshot("7").settled.assistant.content).toBe("Half an answer");
    expect(getStatuses().get("7")?.status).not.toBe("error-unseen");
  });

  it.each([
    ["the backend has no answer row after the question", { 7: [SAVED[0]] }],
    ["the rows cannot be read", { 7: new TypeError("Failed to fetch") }],
  ])("shows the lost connection after all when %s", async (_label, messages) => {
    const backend = makeBackend({ messages });
    await cutByRestart(backend);
    expect(getSnapshot("7").settled.assistant.content).toBe("Half an answer");

    resumeAfterBackendRestart();

    await vi.waitFor(() =>
      expect(getSnapshot("7").settled.assistant.content).toContain(ERROR_SENTINEL)
    );
    expect(getSnapshot("7").settled.assistant.content).toMatch(/^Half an answer\n\n/);
  });
});

describe("the settle at boot", () => {
  it("is awaited before anything is sent", async () => {
    let answerSettle;
    tracedFetchMock.mockImplementation(
      () =>
        new Promise((resolve) => {
          answerSettle = () => resolve(json({ dumped: {}, failed: [] }));
        })
    );
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    settleQueuedMessages();
    send("7", { question: "early" });
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(backend.queries("7")).toHaveLength(0);
    answerSettle();
    await waitForQuery(backend, "7");
    expect(tracedFetchMock).toHaveBeenCalledTimes(1);
  });
});

describe("a regenerate and the queue", () => {
  const ARGS = { userMessageId: 11, question: "stored question", baselineRowId: 12 };

  // Conversation 9 holds the engine, so conversation 7's items wait.
  const holdEngine = async (backend) => {
    send("9", { question: "holder" });
    await waitForQuery(backend, "9");
  };

  it("is never mirrored to the backend's queue and posts no queue_id", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    await holdEngine(backend);

    regenerate("7", ARGS);
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(backend.mirrors("7")).toHaveLength(0);

    backend.stream("9").push({ t: "done" });
    backend.stream("9").end();
    await waitForQuery(backend, "7");
    expect(backend.queries("7")[0].body).toEqual({
      regenerate: true,
      regenerate_user_message_id: 11,
      client_turn_id: expect.any(String),
    });
    expect(backend.mirrors("7")).toHaveLength(0);
    expect(backend.deletes()).toHaveLength(0);
  });

  it("is cancelled, never returned, by Stop, which still returns the plain messages", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    await holdEngine(backend);
    regenerate("7", ARGS);
    send("7", { question: "typed" });

    expect(returnQueued("7")).toBe(2);
    expect(getSnapshot("7").queue).toEqual([]);
    await vi.waitFor(() => expect(takeRestores("7").map((r) => r.text)).toEqual(["typed"]));
    backend.stream("9").push({ t: "done" });
    backend.stream("9").end();
    await vi.waitFor(() => expect(getSnapshot("9").endedSeq).toBe(1));
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(backend.queries("7")).toHaveLength(0);
  });

  it("is skipped by a click on it and by Arrow Up's last queued message", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    await holdEngine(backend);
    regenerate("7", ARGS);
    const regenerateTurnId = getSnapshot("7").queue[0].turnId;

    expect(returnQueuedItem("7", regenerateTurnId)).toBe(false);
    expect(returnLastQueued("7")).toBe(false);
    expect(getSnapshot("7").queue).toHaveLength(1);

    send("7", { question: "typed" });
    expect(returnLastQueued("7")).toBe(true);
    await vi.waitFor(() => expect(takeRestores("7").map((r) => r.text)).toEqual(["typed"]));
    // The regenerate stays queued behind it.
    expect(getSnapshot("7").queue.map((q) => q.regenerate)).toEqual([true]);
  });

  it("a failed answer in this conversation cancels it rather than returning it to the composer", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "one" });
    await waitForQuery(backend, "7");
    regenerate("7", ARGS);
    send("7", { question: "two" });

    backend.stream("7").push({ t: "error", text: "[ERROR_MESSAGE_SYSTEM] failed" });
    backend.stream("7").push({ t: "done" });
    backend.stream("7").end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));

    // The lost message and the plain queued one come back; the regenerate's
    // stored question never does.
    expect(takeRestores("7").map((r) => r.text)).toEqual(["one\n\ntwo"]);
    expect(getSnapshot("7").queue).toEqual([]);
  });

  it("a regenerate lost before the backend named its question does not put its question in the composer", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    regenerate("7", ARGS);
    await waitForQuery(backend, "7");

    backend.stream("7").fail(new Error("socket closed"));
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));

    expect(takeRestores("7")).toEqual([]);
    expect(getSnapshot("7").regenerateNotice).toBe("unsure");
    expect(backend.deletes()).toHaveLength(0);
  });
});

// The system notifications (shared/attention): which ends are announced, and
// the answer withheld while its conversation's queue goes on.
describe("the turn-ended signal (system notifications)", () => {
  const goneEvent = {
    t: "error",
    text: "[ERROR] This queued message was already sent or put back in the conversation.",
    refused: "queue_item_gone",
  };
  const listen = () => {
    const ends = [];
    onTurnEnded((event) => ends.push(event));
    return ends;
  };
  const announced = () => {
    const answers = [];
    createConversationAttentionSource().onAnswerEnded((answer) => answers.push(answer));
    return answers;
  };

  it("announces a failure for a turn refused before its stream (5xx)", async () => {
    const backend = makeBackend({ onQuery: () => ({ ok: false, status: 503 }) });
    configureTurnStore({ fetcher: backend.fetcher });
    const ends = listen();
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(ends).toHaveLength(1));
    expect(ends[0]).toMatchObject({ id: "7", outcome: "failed" });
    expect(getStatuses().get("7").status).toBe("error-unseen");
  });

  it("announces a failure for a turn whose turn id the backend refused", async () => {
    const backend = makeBackend({
      onQuery: () => ({
        ok: false,
        status: 409,
        json: async () => ({ error: { detail: { reason: "turn_id_reused" } } }),
      }),
    });
    configureTurnStore({ fetcher: backend.fetcher });
    const ends = listen();
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(ends).toHaveLength(1));
    expect(ends[0].outcome).toBe("failed");
  });

  it("announces a failure for a turn lost before its question was written", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    const ends = listen();
    send("7", { question: "hi" });
    await waitForQuery(backend, "7");
    backend.stream("7").fail(new TypeError("network error"));
    await vi.waitFor(() => expect(ends).toHaveLength(1));
    expect(ends[0].outcome).toBe("failed");
  });

  it("says nothing of an answer a backend restart the user asked for cut", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    const ends = listen();
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    backend.stream("7").push({ t: "turn", user_message_id: 2 });
    await vi.waitFor(() => expect(getSnapshot("7").live.userMessageId).toBe(2));
    holdForBackendRestart();
    backend.stream("7").fail(new TypeError("network error"));
    await vi.waitFor(() => expect(getSnapshot("7").live).toBe(null));
    resumeAfterBackendRestart();
    expect(ends).toEqual([]);
  });

  it("says nothing of a message taken back", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    const ends = listen();
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    backend.stream("7").push({ t: "turn", user_message_id: 2 });
    await vi.waitFor(() => expect(getSnapshot("7").live.userMessageId).toBe(2));
    await retract("7", getSnapshot("7").live.turnId);
    await vi.waitFor(() => expect(getSnapshot("7").live).toBe(null));
    expect(ends).toEqual([]);
  });

  it("says nothing of a queued message the backend no longer held", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    send("7", { question: "gone" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(1));
    const ends = listen();
    backend.stream("7", 0).push({ t: "turn", user_message_id: 2 }, { t: "done" });
    backend.stream("7", 0).end();
    await waitForQuery(backend, "7", 2);
    backend.stream("7", 1).push(goneEvent, { t: "done" });
    backend.stream("7", 1).end();
    await vi.waitFor(() => expect(getSnapshot("7").queueNotice).toMatchObject({ kind: "gone" }));
    // The first answer's end, withheld behind the queue; nothing for "gone".
    expect(ends.map((event) => event.queued)).toEqual([1]);
  });

  it("announces the withheld answer when the queue's last message was no longer held", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    const answers = announced();
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    send("7", { question: "gone" });
    await vi.waitFor(() => expect(backend.mirrors("7")).toHaveLength(1));
    backend
      .stream("7", 0)
      .push({ t: "turn", user_message_id: 2 }, { t: "answer", text: "First" }, { t: "done" });
    backend.stream("7", 0).end();
    await waitForQuery(backend, "7", 2);
    expect(answers).toEqual([]);
    backend.stream("7", 1).push(goneEvent, { t: "done" });
    backend.stream("7", 1).end();
    await vi.waitFor(() => expect(answers).toHaveLength(1));
    expect(answers[0]).toMatchObject({ key: "7", outcome: "answered", excerpt: "First" });
    // The first answer is still unseen: the sidebar keeps its dot.
    expect(getStatuses().get("7").status).toBe("done-unseen");
  });

  it("announces the withheld answer when a failure elsewhere hands its queue back", async () => {
    const backend = makeBackend();
    configureTurnStore({ fetcher: backend.fetcher });
    const answers = announced();
    send("7", { question: "live" });
    await waitForQuery(backend, "7");
    send("9", { question: "nine" });
    send("7", { question: "seven" });
    backend
      .stream("7")
      .push({ t: "turn", user_message_id: 2 }, { t: "answer", text: "First" }, { t: "done" });
    backend.stream("7").end();
    await waitForQuery(backend, "9");
    expect(answers).toEqual([]);
    // Nine fails because the model cannot run: every queue goes back.
    backend
      .stream("9")
      .push(
        { t: "turn", user_message_id: 3 },
        { t: "error", text: "[ERROR] gpu", code: "cuda_arch_unsupported" },
        { t: "done" }
      );
    backend.stream("9").end();
    await vi.waitFor(() => expect(answers).toHaveLength(2));
    // Seven's queue goes back while nine's turn ends: either may come first.
    expect(answers.map((answer) => [answer.key, answer.outcome]).sort()).toEqual([
      ["7", "answered"],
      ["9", "failed"],
    ]);
    expect(takeRestores("7").map((r) => r.text)).toEqual(["seven"]);
  });
});
