// The turn store owns the turn: it streams with no page, reattaches, orders
// turns across conversations through the engine slot, and signals the ends.
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";

const { logMock } = vi.hoisted(() => ({
  logMock: { log: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() },
}));
vi.mock("../../utils/logger", () => ({
  createLogger: () => logMock,
  log: logMock,
}));
vi.mock("../../services/api/client", () => ({
  default: { get: vi.fn(async () => []) },
  tracedFetch: vi.fn(async () => {
    throw new Error("tracedFetch must not be called: the test injects its fetcher");
  }),
}));

import {
  acknowledgeSettled,
  cancelQueuedRewrite,
  coverRegenerate,
  beginConversationDelete,
  clearEngineFailure,
  clearMemoryWarning,
  configureTurnStore,
  conversationDeleteFailed,
  dropConversation,
  engineVersion,
  getSnapshot,
  getStatuses,
  isEngineBusy,
  onTurnEnded,
  regenerate,
  retract,
  clearRegenerateNotice,
  resetTurnStore,
  send,
  setViewing,
  stop,
  subscribe,
  takeBackLast,
  returnQueued,
  viewedConversation,
} from "./turnStore";
import { ERROR_SENTINEL } from "../../utils/messageContent";
import { resetComposerDrafts, takeRestores } from "../composerDrafts";

const enc = new TextEncoder();

/** A streaming Response whose body reader is fed chunks on demand. */
function controlledStream() {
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
  let failure = null;
  let failWaiting = null;
  const fail = (error) => {
    failure = error;
    if (failWaiting) {
      const reject = failWaiting;
      failWaiting = null;
      waiting = null;
      reject(error);
    }
  };
  const read = () =>
    new Promise((resolve, reject) => {
      if (failure) {
        reject(failure);
      } else if (queue.length) {
        resolve(queue.shift());
      } else if (ended) {
        resolve({ done: true, value: undefined });
      } else {
        waiting = resolve;
        failWaiting = reject;
      }
    });
  // Real fetch rejects a pending read when the request's signal aborts; the
  // store relies on it to unwind an abandoned turn.
  const bindSignal = (signal) =>
    signal?.addEventListener("abort", () =>
      fail(Object.assign(new Error("Aborted"), { name: "AbortError" }))
    );
  return {
    response: { ok: true, body: { getReader: () => ({ read }) } },
    push,
    end,
    fail,
    bindSignal,
  };
}

const doneStream = () => ({
  ok: true,
  body: { getReader: () => ({ read: async () => ({ done: true, value: undefined }) }) },
});

const jsonResponse = (data) => ({ ok: true, json: async () => data });

/**
 * A fetcher routing by URL substring. `conversations` maps id ->
 * { detail, rows }; `onQuery(id, options)` returns the /query response.
 */
function makeFetcher({ conversations = {}, onQuery, onTitle }) {
  const calls = [];
  const fetcher = vi.fn(async (url, options = {}) => {
    const u = String(url);
    calls.push({ url: u, options });
    const idOf = (re) => u.match(re)?.[1];
    let id;
    if ((id = idOf(/conversations\/(\w+)\/query/))) {
      return onQuery(id, options);
    }
    if ((id = idOf(/conversations\/(\w+)\/generate_title/))) {
      return onTitle ? onTitle(id, options) : doneStream();
    }
    if ((id = idOf(/conversations\/(\w+)\/fetch_messages/))) {
      return jsonResponse(conversations[id]?.rows ?? []);
    }
    if ((id = idOf(/conversations\/(\w+)\/store_error_message/))) {
      return { ok: true, json: async () => ({}) };
    }
    if ((id = idOf(/conversations\/(\w+)$/))) {
      return jsonResponse(conversations[id]?.detail ?? { id: Number(id), name: "Named chat" });
    }
    return jsonResponse([]);
  });
  fetcher.calls = calls;
  fetcher.urls = () => calls.map((c) => c.url);
  return fetcher;
}

// The detail endpoint carries the rows: the probe reads it alone.
const NOT_FIRST = {
  detail: {
    id: 7,
    name: "Named chat",
    ephemeral: false,
    messages: [{ id: 1, sender: "user", content: "earlier" }],
  },
  rows: [{ id: 1, sender: "user", content: "earlier" }],
};

beforeEach(() => {
  resetTurnStore();
  resetComposerDrafts();
  logMock.error.mockClear();
  logMock.info.mockClear();
});
afterEach(() => {
  resetTurnStore();
});

describe("turnStore.send", () => {
  it("streams into the snapshot, coalescing tokens, and settles with the exact text", async () => {
    const ctrl = controlledStream();
    const fetcher = makeFetcher({ conversations: { 7: NOT_FIRST }, onQuery: () => ctrl.response });
    configureTurnStore({ fetcher });

    send("7", { question: "hi" });
    expect(getSnapshot("7").status).toBe("queued");

    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    expect(getSnapshot("7").live.user.content).toBe("hi");

    ctrl.push('{"t":"answer","text":"Hello "}\n');
    ctrl.push('{"t":"answer","text":"world"}\n');
    await vi.waitFor(() => expect(getSnapshot("7").live.assistant.content).toBe("Hello world"));
    expect(getSnapshot("7").status).toBe("streaming");

    ctrl.push('{"t":"done"}\n');
    ctrl.end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));
    const snapshot = getSnapshot("7");
    expect(snapshot.live).toBe(null);
    expect(snapshot.settled.assistant.content).toBe("Hello world");
    expect(engineVersion()).toBe(1);
    expect(isEngineBusy()).toBe(false);
  });

  it("keeps accumulating with no subscriber, and a late subscriber reads it all", async () => {
    const ctrl = controlledStream();
    const fetcher = makeFetcher({ conversations: { 7: NOT_FIRST }, onQuery: () => ctrl.response });
    configureTurnStore({ fetcher });

    const seen = vi.fn();
    const unsubscribe = subscribe(seen);
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    unsubscribe();

    // The page left: the turn keeps running.
    ctrl.push('{"t":"answer","text":"written while away"}\n');
    await vi.waitFor(() =>
      expect(getSnapshot("7").live.assistant.content).toBe("written while away")
    );

    // The page is back: it reads the accumulated text and keeps receiving.
    const again = vi.fn();
    subscribe(again);
    ctrl.push('{"t":"answer","text":" and more"}\n');
    await vi.waitFor(() =>
      expect(getSnapshot("7").live.assistant.content).toBe("written while away and more")
    );
    expect(again).toHaveBeenCalled();
    ctrl.push('{"t":"done"}\n');
    ctrl.end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));
  });

  it("derives the first message itself: default name and no rows run the title before /query, as one slot hold", async () => {
    const title = controlledStream();
    const ctrl = controlledStream();
    const ctrlB = controlledStream();
    const fetcher = makeFetcher({
      conversations: {
        7: { detail: { id: 7, name: "New Conversation", ephemeral: false, messages: [] } },
        9: NOT_FIRST,
      },
      onQuery: (id) => (id === "7" ? ctrl.response : ctrlB.response),
      onTitle: () => title.response,
    });
    configureTurnStore({ fetcher });

    send("7", { question: "hi" });
    await vi.waitFor(() =>
      expect(fetcher.urls().some((u) => u.includes("generate_title"))).toBe(true)
    );
    // The title holds the slot with the query: another conversation's send
    // posts nothing until BOTH are done.
    send("9", { question: "yo" });
    expect(getSnapshot("9").status).toBe("queued");

    title.push("A good");
    await vi.waitFor(() => expect(getSnapshot("7").titleDraft).toBe("A good"));
    title.push(" title");
    title.end();
    await vi.waitFor(() => expect(fetcher.urls().some((u) => u.includes("/7/query"))).toBe(true));
    expect(getSnapshot("7").titleDraft).toBe("A good title");
    expect(getSnapshot("7").live.firstReply).toBe(true);
    expect(fetcher.urls().some((u) => u.includes("/9/query"))).toBe(false);
    expect(getSnapshot("9").status).toBe("queued");

    // The title ran before /query.
    const order = fetcher.urls().filter((u) => u.includes("title") || u.includes("/7/query"));
    expect(order[0]).toContain("generate_title");
    expect(order[1]).toContain("/7/query");

    ctrl.push('{"t":"done"}\n');
    ctrl.end();
    await vi.waitFor(() => expect(fetcher.urls().some((u) => u.includes("/9/query"))).toBe(true));
    ctrlB.push('{"t":"done"}\n');
    ctrlB.end();
    await vi.waitFor(() => expect(getSnapshot("9").endedSeq).toBe(1));
  });

  it("runs no title for a conversation that has rows or a name", async () => {
    const ctrl = controlledStream();
    const fetcher = makeFetcher({ conversations: { 7: NOT_FIRST }, onQuery: () => ctrl.response });
    configureTurnStore({ fetcher });
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(fetcher.urls().some((u) => u.includes("/7/query"))).toBe(true));
    expect(fetcher.urls().some((u) => u.includes("generate_title"))).toBe(false);
    expect(getSnapshot("7").live.firstReply).toBe(false);
    ctrl.push('{"t":"done"}\n');
    ctrl.end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));
  });

  it("sends the client_turn_id and reads the persisted ids from turn and done", async () => {
    const ctrl = controlledStream();
    const fetcher = makeFetcher({ conversations: { 7: NOT_FIRST }, onQuery: () => ctrl.response });
    configureTurnStore({ fetcher });
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    const query = fetcher.calls.find((c) => c.url.includes("/query"));
    const turnId = JSON.parse(query.options.body).client_turn_id;
    expect(turnId).toBe(getSnapshot("7").live.turnId);

    ctrl.push(`{"t":"turn","user_message_id":41,"client_turn_id":"${turnId}"}\n`);
    await vi.waitFor(() => expect(getSnapshot("7").live.userMessageId).toBe(41));
    // The turn event does not end the waiting state.
    expect(getSnapshot("7").status).toBe("waiting");

    ctrl.push('{"t":"answer","text":"hi"}\n');
    ctrl.push('{"t":"done","user_message_id":41,"assistant_message_id":42}\n');
    ctrl.end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));
    expect(getSnapshot("7").settled.userMessageId).toBe(41);
    expect(getSnapshot("7").settled.assistantMessageId).toBe(42);
  });
});

describe("turn ends", () => {
  it("marks an end done-unseen when the conversation is not viewed, idle when it is", async () => {
    const ctrl = controlledStream();
    const ctrl2 = controlledStream();
    let queries = 0;
    const fetcher = makeFetcher({
      conversations: { 7: NOT_FIRST },
      onQuery: () => (++queries === 1 ? ctrl.response : ctrl2.response),
    });
    configureTurnStore({ fetcher });

    // Nobody views it: the end is an unseen answer.
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    ctrl.push('{"t":"answer","text":"x"}\n{"t":"done"}\n');
    ctrl.end();
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("done-unseen"));

    // Viewing clears it.
    setViewing("7");
    expect(getSnapshot("7").status).toBe("idle");

    // Viewed while it ends: never marked unseen.
    send("7", { question: "again" });
    await vi.waitFor(() => expect(getSnapshot("7").live).not.toBe(null));
    ctrl2.push('{"t":"answer","text":"y"}\n{"t":"done"}\n');
    ctrl2.end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(2));
    expect(getSnapshot("7").status).toBe("idle");
  });

  it("marks a failed turn error-unseen and raises the engine failure", async () => {
    const ctrl = controlledStream();
    const fetcher = makeFetcher({ conversations: { 7: NOT_FIRST }, onQuery: () => ctrl.response });
    configureTurnStore({ fetcher });
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    ctrl.push(
      `{"t":"error","text":"${ERROR_SENTINEL} failed","code":"GPU_TOO_OLD","raw":"line"}\n`
    );
    ctrl.push('{"t":"done"}\n');
    ctrl.end();
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("error-unseen"));
    expect(getSnapshot("7").engineFailure).toEqual({ code: "GPU_TOO_OLD", raw: "line" });
    clearEngineFailure("7");
    expect(getSnapshot("7").engineFailure).toBe(null);
  });

  it("acknowledgeSettled drops the covered turn from the snapshot", async () => {
    const ctrl = controlledStream();
    const fetcher = makeFetcher({ conversations: { 7: NOT_FIRST }, onQuery: () => ctrl.response });
    configureTurnStore({ fetcher });
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    ctrl.push('{"t":"answer","text":"x"}\n{"t":"done"}\n');
    ctrl.end();
    await vi.waitFor(() => expect(getSnapshot("7").settled).not.toBe(null));
    acknowledgeSettled("7");
    expect(getSnapshot("7").settled).toBe(null);
  });

  it("keeps the memory warning the turn carried and clears it by reason", async () => {
    const ctrl = controlledStream();
    const fetcher = makeFetcher({ conversations: { 7: NOT_FIRST }, onQuery: () => ctrl.response });
    configureTurnStore({ fetcher });
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    ctrl.push('{"t":"memory_warning","reason":"gpu_contention"}\n');
    await vi.waitFor(() =>
      expect(getSnapshot("7").memoryWarning).toEqual({
        reason: "gpu_contention",
        footprintBytes: undefined,
      })
    );
    // Still the waiting state: a memory warning is not the model speaking.
    expect(getSnapshot("7").status).toBe("waiting");
    ctrl.push('{"t":"answer","text":"x"}\n{"t":"done"}\n');
    ctrl.end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));
    // The turn carried a warning: it stays after the end.
    expect(getSnapshot("7").memoryWarning?.reason).toBe("gpu_contention");
    clearMemoryWarning("7", { reason: "bound" });
    expect(getSnapshot("7").memoryWarning?.reason).toBe("gpu_contention");
    clearMemoryWarning("7", { reason: "gpu_contention" });
    expect(getSnapshot("7").memoryWarning).toBe(null);
  });
});

describe("dropConversation", () => {
  it("aborts the live turn silently: no red bubble, no ERROR record, slot freed", async () => {
    const ctrl = controlledStream();
    const fetcher = makeFetcher({
      conversations: { 7: NOT_FIRST },
      onQuery: (id, options) => {
        ctrl.bindSignal(options.signal);
        return ctrl.response;
      },
    });
    configureTurnStore({ fetcher });
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    ctrl.push('{"t":"answer","text":"Partial"}\n');
    await vi.waitFor(() => expect(getSnapshot("7").live.assistant.content).toBe("Partial"));

    const query = fetcher.calls.find((c) => c.url.includes("/query"));
    dropConversation("7");
    expect(query.options.signal.aborted).toBe(true);

    await vi.waitFor(() => expect(isEngineBusy()).toBe(false));
    expect(getSnapshot("7").status).toBe("idle");
    expect(getSnapshot("7").live).toBe(null);
    expect(getStatuses().has("7")).toBe(false);
    expect(fetcher.urls().some((u) => u.includes("store_error_message"))).toBe(false);
    expect(logMock.error).not.toHaveBeenCalled();
    expect(logMock.info).toHaveBeenCalled();
  });

  it("drops a queued turn before it ever posts", async () => {
    const ctrl = controlledStream();
    const fetcher = makeFetcher({
      conversations: { 7: NOT_FIRST, 9: NOT_FIRST },
      onQuery: () => ctrl.response,
    });
    configureTurnStore({ fetcher });
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    send("9", { question: "queued" });
    expect(getSnapshot("9").status).toBe("queued");
    dropConversation("9");
    ctrl.push('{"t":"done"}\n');
    ctrl.end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));
    await vi.waitFor(() => expect(isEngineBusy()).toBe(false));
    expect(fetcher.urls().some((u) => u.includes("/9/query"))).toBe(false);
  });
});

describe("stop", () => {
  it("aborts the live turn silently and keeps the partial text; no unseen mark", async () => {
    const ctrl = controlledStream();
    const fetcher = makeFetcher({
      conversations: { 7: NOT_FIRST },
      onQuery: (id, options) => {
        ctrl.bindSignal(options.signal);
        return ctrl.response;
      },
    });
    configureTurnStore({ fetcher });
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    ctrl.push('{"t":"answer","text":"Partial"}\n');
    await vi.waitFor(() => expect(getSnapshot("7").live.assistant.content).toBe("Partial"));

    stop("7");
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));
    const snapshot = getSnapshot("7");
    expect(snapshot.live).toBe(null);
    // The partial answer stays as the answer, with no red line.
    expect(snapshot.settled.assistant.content).toBe("Partial");
    // A turn the user stopped is not an unseen answer.
    expect(snapshot.status).toBe("idle");
    expect(logMock.error).not.toHaveBeenCalled();
    expect(logMock.info).toHaveBeenCalled();
    expect(isEngineBusy()).toBe(false);
  });
});

describe("the title of a cloud conversation", () => {
  let title;
  let answers;
  let retracted;
  let fetcher;
  const asked = () => fetcher.calls.filter((call) => call.url.includes("generate_title"));
  const named = (n = 0) => asked()[n].options.signal.aborted;
  const start = (question = "hi") => {
    send("70", { question });
    return vi.waitFor(() => expect(answers.length).toBeGreaterThan(0));
  };
  const finish = async (seq) => {
    answers.at(-1).push('{"t":"answer","text":"yes"}\n{"t":"done"}\n');
    answers.at(-1).end();
    await vi.waitFor(() => expect(getSnapshot("70").endedSeq).toBe(seq));
  };

  beforeEach(() => {
    title = controlledStream();
    answers = [];
    const provider = { name: "Mock", reach: "internet" };
    const detail = { id: 70, name: "New Conversation", ephemeral: false, messages: [], provider };
    const routes = makeFetcher({
      conversations: { 70: { detail } },
      onQuery: (_id, options) => {
        answers.push(controlledStream());
        answers.at(-1).bindSignal(options.signal);
        return answers.at(-1).response;
      },
      onTitle: (_id, options) => {
        title.bindSignal(options.signal);
        return title.response;
      },
    });
    fetcher = Object.assign(
      (url, options) => (String(url).endsWith("/retract") ? retracted : routes(url, options)),
      { calls: routes.calls }
    );
    configureTurnStore({ fetcher });
  });

  it("is asked for once the question is written, and nothing waits for it", async () => {
    await start();
    expect(asked()).toHaveLength(0);
    answers[0].push('{"t":"turn","user_message_id":1}\n');
    await vi.waitFor(() => expect(asked()).toHaveLength(1));
    // The answer ends first; the title names the conversation all the same.
    await finish(1);
    title.push("A good title");
    title.end();
    await vi.waitFor(() => expect(getSnapshot("70").titleDraft).toBe("A good title"));
    expect(getStatuses().get("70")?.titleDraft).toBe("A good title");
    expect(asked()).toHaveLength(1);
  });

  it("is asked for when the user stopped before the first event", async () => {
    await start();
    stop("70");
    answers[0].push('{"t":"turn","user_message_id":1}\n');
    await vi.waitFor(() => expect(getSnapshot("70").live).toBeNull());
    expect(asked()).toHaveLength(1);
    expect(named()).toBe(false);
  });

  it("ends with a delete, before the DELETE is answered", async () => {
    await start();
    answers[0].push('{"t":"turn","user_message_id":1}\n');
    await vi.waitFor(() => expect(asked()).toHaveLength(1));
    await finish(1);
    beginConversationDelete("70");
    expect(named()).toBe(true);
  });

  it.each([
    [false, "a later exchange"],
    [true, "the first one"],
  ])("a take-back ends it: %s for %s", async (empties) => {
    await start();
    answers[0].push('{"t":"turn","user_message_id":1}\n');
    await vi.waitFor(() => expect(asked()).toHaveLength(1));
    await finish(1);
    retracted = Promise.resolve(jsonResponse({ removed: true, title_reset: empties }));
    await takeBackLast("70", { clientTurnId: "x", fromRowId: 1 });
    expect(named()).toBe(empties);

    send("70", { question: "again" });
    await vi.waitFor(() => expect(answers).toHaveLength(2));
    retracted = Promise.resolve(jsonResponse({ removed: true, title_reset: false }));
    await retract("70");
    expect(named()).toBe(empties);
  });
});

describe("stop during the title phase", () => {
  const FIRST = {
    detail: { id: 7, name: "New Conversation", ephemeral: false, messages: [] },
    rows: [],
  };

  it("still posts the message and ends it at the backend's first event, with no title", async () => {
    const title = controlledStream();
    const query = controlledStream();
    const fetcher = makeFetcher({
      conversations: { 7: FIRST },
      onTitle: (id, options) => {
        title.bindSignal(options.signal);
        return title.response;
      },
      onQuery: (id, options) => {
        query.bindSignal(options.signal);
        return query.response;
      },
    });
    configureTurnStore({ fetcher });
    send("7", { question: "hello" });
    await vi.waitFor(() =>
      expect(fetcher.urls().some((u) => u.includes("generate_title"))).toBe(true)
    );
    title.push("Half a ti");
    await vi.waitFor(() => expect(getSnapshot("7").titleDraft).toBe("Half a ti"));

    stop("7");

    // The title is abandoned and never shown; the message goes out anyway.
    await vi.waitFor(() => expect(fetcher.urls().some((u) => u.includes("/query"))).toBe(true));
    expect(getSnapshot("7").titleDraft).toBeNull();
    const queryCall = fetcher.calls.find((c) => c.url.includes("/query"));
    expect(queryCall.options.signal.aborted).toBe(false);
    expect(getSnapshot("7").live).not.toBeNull();

    // Once the backend names the turn (the question is persisted), it ends.
    query.push('{"t":"turn","user_message_id":5}\n');
    await vi.waitFor(() => expect(getSnapshot("7").live).toBeNull());
    expect(queryCall.options.signal.aborted).toBe(true);
    expect(getSnapshot("7").settled.userMessageId).toBe(5);
    expect(getSnapshot("7").status).toBe("idle");
    expect(getSnapshot("7").endedSeq).toBe(1);
    expect(logMock.error).not.toHaveBeenCalled();
    expect(isEngineBusy()).toBe(false);
  });

  it("stops at once once the backend has answered", async () => {
    const query = controlledStream();
    const fetcher = makeFetcher({
      conversations: { 7: NOT_FIRST },
      onQuery: (id, options) => {
        query.bindSignal(options.signal);
        return query.response;
      },
    });
    configureTurnStore({ fetcher });
    send("7", { question: "hello" });
    await vi.waitFor(() => expect(fetcher.urls().some((u) => u.includes("/query"))).toBe(true));
    query.push('{"t":"turn","user_message_id":5}\n');
    await vi.waitFor(() => expect(getSnapshot("7").live.userMessageId).toBe(5));
    stop("7");
    await vi.waitFor(() => expect(getSnapshot("7").live).toBeNull());
  });
});

describe("returnQueued (Stop with messages waiting)", () => {
  it("hands the queued messages back in order, posts none, leaves other conversations alone", async () => {
    const ctrl7 = controlledStream();
    const ctrl9 = controlledStream();
    const fetcher = makeFetcher({
      conversations: { 7: NOT_FIRST, 9: NOT_FIRST },
      onQuery: (id, options) => {
        const ctrl = id === "7" ? ctrl7 : ctrl9;
        ctrl.bindSignal(options.signal);
        return ctrl.response;
      },
    });
    configureTurnStore({ fetcher });
    send("7", { question: "one" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    // The backend has named the turn: Stop ends it at once.
    ctrl7.push('{"t":"turn","user_message_id":1}\n');
    await vi.waitFor(() => expect(getSnapshot("7").live.userMessageId).toBe(1));
    send("7", {
      question: "two",
      images: ["data:x"],
      imagePaths: ["/p.png"],
      attachments: ["/a.pdf"],
    });
    send("7", { question: "three" });
    send("9", { question: "other" });
    expect(getSnapshot("7").queue).toHaveLength(2);

    expect(returnQueued("7")).toBe(2);
    await vi.waitFor(() =>
      expect(takeRestores("7")).toEqual([
        {
          text: "two\n\nthree",
          images: ["data:x"],
          imagePaths: ["/p.png"],
          attachments: [{ name: "a.pdf", path: "/a.pdf" }],
        },
      ])
    );
    expect(getSnapshot("7").queue).toHaveLength(0);
    // Another conversation's queue is untouched.
    expect(getSnapshot("9").queue).toHaveLength(1);

    stop("7");
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));
    await vi.waitFor(() => expect(getSnapshot("9").live?.user.content).toBe("other"));
    const queries = fetcher.urls().filter((u) => u.endsWith("/query"));
    expect(queries).toHaveLength(2);
    // Stopping marks nothing unseen and notifies nobody.
    expect(getSnapshot("7").status).toBe("idle");
    expect(returnQueued("7")).toBe(0);
  });
});

describe("the memory warning across turn outcomes", () => {
  it("is kept when the backend refuses the turn (non-OK HTTP): only a streamed turn clears it", async () => {
    const ctrl = controlledStream();
    let queries = 0;
    const fetcher = makeFetcher({
      conversations: { 7: NOT_FIRST },
      onQuery: () => (++queries === 1 ? ctrl.response : { ok: false, status: 500 }),
    });
    configureTurnStore({ fetcher });

    // A streamed turn carries the warning.
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    ctrl.push('{"t":"memory_warning","reason":"bound","footprint_bytes":9}\n');
    ctrl.push('{"t":"answer","text":"x"}\n{"t":"done"}\n');
    ctrl.end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));
    expect(getSnapshot("7").memoryWarning?.reason).toBe("bound");

    // The next turn is refused outright: it says nothing about the machine's
    // margin, so the warning stays — and nothing was persisted, so no refetch
    // is signalled (`endedSeq` holds) and the settled turn is transient.
    send("7", { question: "again" });
    await vi.waitFor(() => expect(getSnapshot("7").settled?.transient).toBe(true));
    expect(getSnapshot("7").live).toBe(null);
    expect(getSnapshot("7").endedSeq).toBe(1);
    expect(getSnapshot("7").memoryWarning?.reason).toBe("bound");
    expect(fetcher.urls().some((u) => u.includes("store_error_message"))).toBe(false);
  });

  it("is kept by a failed or aborted turn; only a clean done clears it", async () => {
    const streams = [controlledStream(), controlledStream(), controlledStream()];
    let queries = 0;
    const fetcher = makeFetcher({
      conversations: { 7: NOT_FIRST },
      onQuery: (id, options) => {
        const stream = streams[queries++];
        stream.bindSignal(options.signal);
        return stream.response;
      },
    });
    configureTurnStore({ fetcher });

    // Turn 1 carries the warning.
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    streams[0].push('{"t":"memory_warning","reason":"bound","footprint_bytes":9}\n');
    streams[0].push('{"t":"answer","text":"x"}\n{"t":"done"}\n');
    streams[0].end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));
    expect(getSnapshot("7").memoryWarning?.reason).toBe("bound");

    // Turn 2 FAILS in-stream (no warning of its own): the margin did not
    // recover — the warning stays.
    send("7", { question: "again" });
    await vi.waitFor(() => expect(getSnapshot("7").live).not.toBe(null));
    streams[1].push('{"t":"error","text":"[ERROR_MESSAGE_SYSTEM] boom"}\n{"t":"done"}\n');
    streams[1].end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(2));
    expect(getSnapshot("7").memoryWarning?.reason).toBe("bound");

    // Turn 3 ends with a clean done and no warning: cleared.
    send("7", { question: "better" });
    await vi.waitFor(() => expect(getSnapshot("7").live).not.toBe(null));
    streams[2].push('{"t":"answer","text":"ok"}\n{"t":"done"}\n');
    streams[2].end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(3));
    expect(getSnapshot("7").memoryWarning).toBe(null);
  });
});

describe("deleting a conversation", () => {
  it("holds the queue while the DELETE runs: a failed delete loses nothing", async () => {
    const ctrl = controlledStream();
    const ctrl2 = controlledStream();
    let queries = 0;
    const fetcher = makeFetcher({
      conversations: { 7: NOT_FIRST },
      onQuery: (id, options) => {
        queries += 1;
        if (queries === 1) {
          ctrl.bindSignal(options.signal);
          return ctrl.response;
        }
        return ctrl2.response;
      },
    });
    configureTurnStore({ fetcher });
    send("7", { question: "one" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    send("7", { question: "two" });
    expect(getSnapshot("7").queue).toHaveLength(1);

    // The DELETE goes out: the live turn is aborted at once, the queued
    // message holds instead of posting.
    beginConversationDelete("7");
    await vi.waitFor(() => expect(getSnapshot("7").live).toBe(null));
    await new Promise((resolve) => setTimeout(resolve, 60));
    expect(queries).toBe(1);
    expect(getSnapshot("7").queue).toHaveLength(1);

    // The DELETE failed: the queued message dispatches, nothing was lost.
    conversationDeleteFailed("7");
    await vi.waitFor(() => expect(queries).toBe(2));
    await vi.waitFor(() => expect(getSnapshot("7").live?.user.content).toBe("two"));
    ctrl2.push('{"t":"done"}\n');
    ctrl2.end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(2));
  });

  it("drops the held queue once the delete succeeded", async () => {
    const ctrl = controlledStream();
    const fetcher = makeFetcher({
      conversations: { 7: NOT_FIRST },
      onQuery: (id, options) => {
        ctrl.bindSignal(options.signal);
        return ctrl.response;
      },
    });
    configureTurnStore({ fetcher });
    send("7", { question: "one" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    send("7", { question: "two" });

    beginConversationDelete("7");
    dropConversation("7");
    await vi.waitFor(() => expect(isEngineBusy()).toBe(false));
    expect(getSnapshot("7").queue).toHaveLength(0);
    expect(fetcher.urls().filter((u) => u.includes("/query"))).toHaveLength(1);
  });
});

describe("a long reasoning stream", () => {
  it("reduces a few thousand thinking events in linear-ish time", async () => {
    const COUNT = 3000;
    const lines = Array.from(
      { length: COUNT },
      (_, i) => `{"t":"thinking","text":"step ${i} "}`
    ).join("\n");
    const ctrl = controlledStream();
    const fetcher = makeFetcher({ conversations: { 7: NOT_FIRST }, onQuery: () => ctrl.response });
    configureTurnStore({ fetcher });
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));

    const started = Date.now();
    ctrl.push(`${lines}\n{"t":"done"}\n`);
    ctrl.end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1), { timeout: 10_000 });
    const elapsed = Date.now() - started;
    expect(getSnapshot("7").settled.assistant.trace).toHaveLength(COUNT);
    // Generous bound: the reduction is O(1) per line and the snapshot is
    // built once per coalesced publish, so thousands of events stay cheap.
    expect(elapsed).toBeLessThan(2000);
  });
});

describe("the engine slot orders turns across conversations", () => {
  it("FIFO between two conversations: B waits for A and dispatches with no page", async () => {
    const ctrlA = controlledStream();
    const ctrlB = controlledStream();
    const fetcher = makeFetcher({
      conversations: { 7: NOT_FIRST, 9: NOT_FIRST },
      onQuery: (id) => (id === "7" ? ctrlA.response : ctrlB.response),
    });
    configureTurnStore({ fetcher });

    send("7", { question: "a" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    send("9", { question: "b" });
    expect(getSnapshot("9").status).toBe("queued");
    expect(getSnapshot("9").queue).toHaveLength(1);

    ctrlA.push('{"t":"answer","text":"A"}\n{"t":"done"}\n');
    ctrlA.end();
    await vi.waitFor(() => expect(fetcher.urls().some((u) => u.includes("/9/query"))).toBe(true));
    await vi.waitFor(() => expect(getSnapshot("9").status).toBe("waiting"));
    ctrlB.push('{"t":"answer","text":"B"}\n{"t":"done"}\n');
    ctrlB.end();
    await vi.waitFor(() => expect(getSnapshot("9").endedSeq).toBe(1));
    expect(getSnapshot("9").settled.assistant.content).toBe("B");
    expect(engineVersion()).toBe(2);
  });

  it("raises a queued item's baseline to the ids the earlier turn persisted", async () => {
    // "continue" sent twice — one live, one queued with the same send-time
    // baseline: once the first turn reports its row ids, the queued turn's
    // baseline rises above them, so the first turn's row can never cover the
    // second's bubble.
    const ctrl1 = controlledStream();
    const ctrl2 = controlledStream();
    let queries = 0;
    const fetcher = makeFetcher({
      conversations: { 7: NOT_FIRST },
      onQuery: () => (++queries === 1 ? ctrl1.response : ctrl2.response),
    });
    configureTurnStore({ fetcher });

    send("7", { question: "continue", baselineRowId: 2 });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    send("7", { question: "continue", baselineRowId: 2 });

    ctrl1.push('{"t":"turn","user_message_id":10}\n');
    ctrl1.push('{"t":"answer","text":"going"}\n');
    ctrl1.push('{"t":"done","user_message_id":10,"assistant_message_id":11}\n');
    ctrl1.end();

    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));
    await vi.waitFor(() => expect(getSnapshot("7").live).not.toBe(null));
    expect(getSnapshot("7").live.baselineRowId).toBe(11);
    ctrl2.push('{"t":"done"}\n');
    ctrl2.end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(2));
  });

  it("a second send in the same conversation queues here and runs after", async () => {
    const ctrl1 = controlledStream();
    const ctrl2 = controlledStream();
    let queries = 0;
    const fetcher = makeFetcher({
      conversations: { 7: NOT_FIRST },
      onQuery: () => (++queries === 1 ? ctrl1.response : ctrl2.response),
    });
    configureTurnStore({ fetcher });
    send("7", { question: "one" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    send("7", { question: "two" });
    expect(getSnapshot("7").queue.map((q) => q.user.content)).toEqual(["two"]);

    ctrl1.push('{"t":"done"}\n');
    ctrl1.end();
    await vi.waitFor(() => expect(getSnapshot("7").live?.user.content).toBe("two"));
    ctrl2.push('{"t":"done"}\n');
    ctrl2.end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(2));
  });
});

describe("the turn-ended signal (system notifications)", () => {
  const streamed = (ctrl) => ({
    conversations: { 7: NOT_FIRST },
    onQuery: (id, options) => {
      ctrl.bindSignal(options.signal);
      return ctrl.response;
    },
  });

  it("tells who listens that an answer ended, with its text, after the status changed", async () => {
    const ctrl = controlledStream();
    configureTurnStore({ fetcher: makeFetcher(streamed(ctrl)) });
    const ends = [];
    const unsubscribe = onTurnEnded((event) =>
      ends.push({ ...event, status: getStatuses().get("7").status })
    );
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    ctrl.push('{"t":"answer","text":"Hello world"}\n{"t":"done"}\n');
    ctrl.end();
    await vi.waitFor(() => expect(ends).toHaveLength(1));
    expect(ends[0]).toEqual({
      id: "7",
      outcome: "answered",
      content: "Hello world",
      queued: 0,
      titleDraft: null,
      status: "done-unseen",
    });
    unsubscribe();
  });

  it("says a failed answer failed", async () => {
    const ctrl = controlledStream();
    configureTurnStore({ fetcher: makeFetcher(streamed(ctrl)) });
    const ends = [];
    onTurnEnded((event) => ends.push(event));
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    ctrl.push('{"t":"turn","user_message_id":41}\n');
    ctrl.push(`{"t":"error","text":"${ERROR_SENTINEL} failed"}\n{"t":"done"}\n`);
    ctrl.end();
    await vi.waitFor(() => expect(ends).toHaveLength(1));
    expect(ends[0].outcome).toBe("failed");
  });

  it("says a turn refused before it ran, or lost before its question was written, failed", async () => {
    const ctrl = controlledStream();
    let queries = 0;
    configureTurnStore({
      fetcher: makeFetcher({
        conversations: { 7: NOT_FIRST },
        onQuery: (id, options) => {
          queries += 1;
          if (queries === 1) {
            return { ok: false, status: 500 };
          }
          ctrl.bindSignal(options.signal);
          return ctrl.response;
        },
      }),
    });
    const ends = [];
    onTurnEnded((event) => ends.push(event));
    // Refused outright: the message comes back to the composer, the red dot
    // shows, and the notification says the answer failed.
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(ends).toHaveLength(1));
    await vi.waitFor(() => expect(isEngineBusy()).toBe(false));
    // The connection drops before the backend named the question.
    send("7", { question: "again" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    ctrl.fail(new Error("socket hang up"));
    await vi.waitFor(() => expect(ends).toHaveLength(2));
    expect(ends.map((event) => event.outcome)).toEqual(["failed", "failed"]);
    expect(getStatuses().get("7").status).toBe("error-unseen");
  });

  it("says nothing of an answer the user stopped, or of a conversation dropped", async () => {
    const ctrl = controlledStream();
    configureTurnStore({ fetcher: makeFetcher(streamed(ctrl)) });
    const listener = vi.fn();
    onTurnEnded(listener);
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    // Stopped once its question is written and the answer has begun.
    ctrl.push('{"t":"turn","user_message_id":41}\n{"t":"answer","text":"Partial"}\n');
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("streaming"));
    stop("7");
    await vi.waitFor(() => expect(getSnapshot("7").live).toBe(null));
    await vi.waitFor(() => expect(isEngineBusy()).toBe(false));

    const ctrl2 = controlledStream();
    configureTurnStore({ fetcher: makeFetcher(streamed(ctrl2)) });
    send("7", { question: "again" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    dropConversation("7");
    await vi.waitFor(() => expect(isEngineBusy()).toBe(false));
    expect(listener).not.toHaveBeenCalled();
  });

  it("says nothing of a turn stopped before the backend's first event", async () => {
    const ctrl = controlledStream();
    configureTurnStore({ fetcher: makeFetcher(streamed(ctrl)) });
    const listener = vi.fn();
    onTurnEnded(listener);
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    stop("7");
    // The question goes out anyway and the turn ends at its first event.
    ctrl.push('{"t":"turn","user_message_id":41}\n');
    await vi.waitFor(() => expect(getSnapshot("7").live).toBe(null));
    await vi.waitFor(() => expect(isEngineBusy()).toBe(false));
    expect(listener).not.toHaveBeenCalled();
  });

  it("announces a regenerated answer, never a refused regenerate", async () => {
    const refused = controlledStream();
    const answered = controlledStream();
    let queries = 0;
    configureTurnStore({
      fetcher: makeFetcher({
        conversations: { 7: NOT_FIRST },
        onQuery: () => (++queries === 1 ? refused.response : answered.response),
      }),
    });
    const ends = [];
    onTurnEnded((event) => ends.push(event));
    const ARGS = { userMessageId: 11, question: "hi", baselineRowId: 12 };

    regenerate("7", ARGS);
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    refused.push('{"t":"error","refused":"summarized_zone","text":"no"}\n{"t":"done"}\n');
    refused.end();
    await vi.waitFor(() => expect(getSnapshot("7").live).toBe(null));
    await vi.waitFor(() => expect(isEngineBusy()).toBe(false));
    expect(ends).toEqual([]);

    regenerate("7", ARGS);
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    answered.push('{"t":"turn","user_message_id":13}\n{"t":"answer","text":"new"}\n');
    answered.push('{"t":"done","user_message_id":13,"assistant_message_id":14}\n');
    answered.end();
    await vi.waitFor(() => expect(ends).toHaveLength(1));
    expect(ends[0]).toMatchObject({ id: "7", outcome: "answered", content: "new" });
  });

  it("names the conversation viewed, for the notification's quiet rule", () => {
    expect(viewedConversation()).toBe(null);
    setViewing(7);
    expect(viewedConversation()).toBe("7");
    setViewing(null);
    expect(viewedConversation()).toBe(null);
  });

  it("keeps ending the turn when a listener throws", async () => {
    const ctrl = controlledStream();
    configureTurnStore({ fetcher: makeFetcher(streamed(ctrl)) });
    onTurnEnded(() => {
      throw new Error("listener bug");
    });
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    ctrl.push('{"t":"answer","text":"x"}\n{"t":"done"}\n');
    ctrl.end();
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("done-unseen"));
    await vi.waitFor(() => expect(isEngineBusy()).toBe(false));
    expect(logMock.error).toHaveBeenCalledTimes(1);
  });
});

describe("statuses for the sidebar", () => {
  it("keeps the map identity across token flushes and changes it on a status change", async () => {
    const ctrl = controlledStream();
    const fetcher = makeFetcher({ conversations: { 7: NOT_FIRST }, onQuery: () => ctrl.response });
    configureTurnStore({ fetcher });
    send("7", { question: "hi" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    ctrl.push('{"t":"answer","text":"a"}\n');
    await vi.waitFor(() => expect(getStatuses().get("7").status).toBe("streaming"));
    const map = getStatuses();
    ctrl.push('{"t":"answer","text":"b"}\n');
    await vi.waitFor(() => expect(getSnapshot("7").live.assistant.content).toBe("ab"));
    expect(getStatuses()).toBe(map);
    ctrl.push('{"t":"done"}\n');
    ctrl.end();
    await vi.waitFor(() => expect(getStatuses().get("7").status).toBe("done-unseen"));
    expect(getStatuses()).not.toBe(map);
  });
});

describe("turnStore.regenerate", () => {
  const ARGS = {
    userMessageId: 11,
    question: "hi",
    images: [],
    attachmentNames: ["a.pdf"],
    baselineRowId: 12,
  };
  const bodyOf = (fetcher) =>
    JSON.parse(fetcher.calls.find((c) => c.url.endsWith("/query")).options.body);

  it("posts the regenerate body alone: no question, images or attachments, a fresh turn id", async () => {
    const ctrl = controlledStream();
    const fetcher = makeFetcher({ conversations: { 7: NOT_FIRST }, onQuery: () => ctrl.response });
    configureTurnStore({ fetcher });

    regenerate("7", ARGS);
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    await vi.waitFor(() => expect(fetcher.urls().some((u) => u.endsWith("/query"))).toBe(true));

    const body = bodyOf(fetcher);
    expect(Object.keys(body).sort()).toEqual([
      "client_turn_id",
      "regenerate",
      "regenerate_user_message_id",
    ]);
    expect(body.regenerate).toBe(true);
    expect(body.regenerate_user_message_id).toBe(11);
    expect(body.client_turn_id).toMatch(/^[0-9a-f-]{36}$/);
    // Not a first exchange: no probe, no title.
    expect(fetcher.urls().some((u) => u.includes("generate_title"))).toBe(false);

    ctrl.push('{"t":"done"}\n');
    ctrl.end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));
  });

  it("shows the question's bubble and the streaming answer, hides the old rows meanwhile and after", async () => {
    const ctrl = controlledStream();
    const fetcher = makeFetcher({ conversations: { 7: NOT_FIRST }, onQuery: () => ctrl.response });
    configureTurnStore({ fetcher });

    regenerate("7", ARGS);
    await vi.waitFor(() => expect(getSnapshot("7").live).not.toBe(null));
    const live = getSnapshot("7").live;
    expect(live.user.content).toBe("hi");
    expect(live.user.attachmentNames).toEqual(["a.pdf"]);
    expect(getSnapshot("7").hidden).toMatchObject({ fromRowId: 11, toRowId: 12 });

    ctrl.push('{"t":"turn","user_message_id":13}\n{"t":"answer","text":"new"}\n');
    await vi.waitFor(() => expect(getSnapshot("7").live.assistant.content).toBe("new"));
    ctrl.push('{"t":"done","user_message_id":13,"assistant_message_id":14}\n');
    ctrl.end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));
    // Settled until a refetch covers it: the old rows stay out of the thread.
    expect(getSnapshot("7").hidden).toMatchObject({ fromRowId: 11, toRowId: 12, newUserId: 13 });
    expect(getSnapshot("7").settled.userMessageId).toBe(13);
  });

  it("queues behind another conversation's turn like any turn", async () => {
    const ctrl = controlledStream();
    const fetcher = makeFetcher({
      conversations: { 7: NOT_FIRST, 8: NOT_FIRST },
      onQuery: (id) => (id === "8" ? ctrl.response : doneStream()),
    });
    configureTurnStore({ fetcher });
    send("8", { question: "other" });
    await vi.waitFor(() => expect(getSnapshot("8").status).toBe("waiting"));

    regenerate("7", ARGS);
    expect(getSnapshot("7").status).toBe("queued");
    expect(getSnapshot("7").queue[0].regenerate).toBe(true);
    expect(fetcher.urls().some((u) => /conversations\/7\/query/.test(u))).toBe(false);

    ctrl.push('{"t":"done"}\n');
    ctrl.end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));
  });

  it.each(["nothing_to_regenerate", "summarized_zone", "turn_in_progress", "history_unclear"])(
    "an in-stream refusal (%s) keeps nothing: a notice, the old rows back, no red bubble",
    async (reason) => {
      const ctrl = controlledStream();
      const fetcher = makeFetcher({
        conversations: { 7: NOT_FIRST },
        onQuery: () => ctrl.response,
      });
      configureTurnStore({ fetcher });

      regenerate("7", ARGS);
      await vi.waitFor(() => expect(getSnapshot("7").live).not.toBe(null));
      ctrl.push(`{"t":"error","text":"${ERROR_SENTINEL} refused","refused":"${reason}"}\n`);
      ctrl.push('{"t":"done","user_message_id":null,"assistant_message_id":null}\n');
      ctrl.end();
      await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));

      const snapshot = getSnapshot("7");
      expect(snapshot.live).toBe(null);
      expect(snapshot.settled).toBe(null);
      expect(snapshot.regenerateNotice).toBe(reason);
      clearRegenerateNotice("7");
      expect(getSnapshot("7").regenerateNotice).toBe(null);
    }
  );

  it.each(["summarized_zone", "nothing_to_regenerate"])(
    "a 409 pre-check (%s) is the same refusal",
    async (reason) => {
      const fetcher = makeFetcher({
        conversations: { 7: NOT_FIRST },
        onQuery: () => ({
          ok: false,
          status: 409,
          json: async () => ({ error: { detail: { reason } } }),
        }),
      });
      configureTurnStore({ fetcher });

      regenerate("7", ARGS);
      await vi.waitFor(() => expect(getSnapshot("7").regenerateNotice).toBe(reason));
      expect(getSnapshot("7").settled).toBe(null);
      expect(getSnapshot("7").live).toBe(null);
    }
  );

  it("a server failure before any stream leaves the rows and says it failed", async () => {
    const fetcher = makeFetcher({
      conversations: { 7: NOT_FIRST },
      onQuery: () => ({ ok: false, status: 500, json: async () => ({}) }),
    });
    configureTurnStore({ fetcher });

    regenerate("7", ARGS);
    await vi.waitFor(() => expect(getSnapshot("7").regenerateNotice).toBe("failed"));
    expect(getSnapshot("7").settled).toBe(null);
  });
});

describe("turnStore.regenerate, stopped", () => {
  const ARGS = { userMessageId: 11, question: "hi", baselineRowId: 12 };
  const start = () => {
    const ctrl = controlledStream();
    const fetcher = makeFetcher({
      conversations: { 7: NOT_FIRST },
      onQuery: (_id, options) => {
        ctrl.bindSignal(options.signal);
        return ctrl.response;
      },
    });
    configureTurnStore({ fetcher });
    regenerate("7", ARGS);
    return ctrl;
  };

  it("lost before its turn event keeps nothing: the old rows come back, a refetch and a notice", async () => {
    const ctrl = start();
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    ctrl.fail(new Error("socket closed"));
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));

    const snapshot = getSnapshot("7");
    expect(snapshot.live).toBe(null);
    expect(snapshot.settled).toBe(null);
    expect(snapshot.regenerateNotice).toBe("unsure");
  });

  it("stopped before its turn event ends at that event: the rewrite is authoritative, nothing is restored", async () => {
    const ctrl = start();
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    stop("7");
    ctrl.push('{"t":"turn","user_message_id":13}\n');
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));

    const { settled, regenerateNotice } = getSnapshot("7");
    expect(regenerateNotice).toBe(null);
    expect(settled.userMessageId).toBe(13);
    expect(getSnapshot("7").hidden).toMatchObject({ fromRowId: 11, toRowId: 12 });
  });

  it("after its turn event settles like any turn, the old rows still hidden", async () => {
    const ctrl = start();
    await vi.waitFor(() => expect(getSnapshot("7").live).not.toBe(null));
    ctrl.push('{"t":"turn","user_message_id":13}\n');
    await vi.waitFor(() => expect(getSnapshot("7").live.userMessageId).toBe(13));
    stop("7");
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));

    const { settled } = getSnapshot("7");
    expect(settled.userMessageId).toBe(13);
    expect(getSnapshot("7").hidden).toMatchObject({ fromRowId: 11, toRowId: 12 });
  });
});

describe("turnStore.regenerate, waiting and ending", () => {
  const ARGS = { userMessageId: 11, question: "hi", baselineRowId: 12 };

  // Another conversation holds the engine: this conversation's items wait.
  const busyElsewhere = async (fetchersExtra = {}) => {
    const other = controlledStream();
    const fetcher = makeFetcher({
      conversations: { 7: NOT_FIRST, 8: NOT_FIRST },
      onQuery: (id, options) => {
        if (id === "8") {
          other.bindSignal(options.signal);
          return other.response;
        }
        return fetchersExtra.onQuery ? fetchersExtra.onQuery(id, options) : doneStream();
      },
    });
    configureTurnStore({ fetcher });
    send("8", { question: "other" });
    await vi.waitFor(() => expect(getSnapshot("8").status).toBe("waiting"));
    return { other, fetcher };
  };
  const posted7 = (fetcher) => fetcher.urls().some((u) => /conversations\/7\/query/.test(u));

  it("returnQueued cancels a waiting regenerate and returns only the plain messages", async () => {
    const { other, fetcher } = await busyElsewhere();
    regenerate("7", ARGS);
    send("7", { question: "typed" });

    expect(returnQueued("7")).toBe(2);
    await vi.waitFor(() => expect(takeRestores("7").map((r) => r.text)).toEqual(["typed"]));
    expect(getSnapshot("7").queue).toEqual([]);

    other.push('{"t":"done"}\n');
    other.end();
    await vi.waitFor(() => expect(getSnapshot("8").endedSeq).toBe(1));
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(posted7(fetcher)).toBe(false);
  });

  it("cancelQueuedRewrite drops it before it sends anything", async () => {
    const { other, fetcher } = await busyElsewhere();
    regenerate("7", ARGS);
    expect(getSnapshot("7").queue[0].regenerate).toBe(true);

    cancelQueuedRewrite("7");
    expect(getSnapshot("7").queue).toEqual([]);
    expect(getSnapshot("7").hidden).toBe(null);

    other.push('{"t":"done"}\n');
    other.end();
    await vi.waitFor(() => expect(getSnapshot("8").endedSeq).toBe(1));
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(posted7(fetcher)).toBe(false);
  });

  it("a connection lost after the backend answered, before the turn, says it is unsure", async () => {
    const ctrl = controlledStream();
    configureTurnStore({
      fetcher: makeFetcher({ conversations: { 7: NOT_FIRST }, onQuery: () => ctrl.response }),
    });
    regenerate("7", ARGS);
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    ctrl.fail(new Error("socket closed"));
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));

    expect(getSnapshot("7").regenerateNotice).toBe("unsure");
    expect(getSnapshot("7").hidden).toBe(null);
  });

  it("a regenerate the user stopped shows no refusal notice", async () => {
    const ctrl = controlledStream();
    configureTurnStore({
      fetcher: makeFetcher({ conversations: { 7: NOT_FIRST }, onQuery: () => ctrl.response }),
    });
    regenerate("7", ARGS);
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("waiting"));
    stop("7");
    ctrl.push(`{"t":"error","text":"${ERROR_SENTINEL} refused","refused":"summarized_zone"}\n`);
    ctrl.push('{"t":"done","user_message_id":null,"assistant_message_id":null}\n');
    ctrl.end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));

    expect(getSnapshot("7").regenerateNotice).toBe(null);
    expect(getSnapshot("7").hidden).toBe(null);
  });

  it("keeps the old rows hidden through a later turn's settle until a refetch holds the rewrite", async () => {
    const streams = [controlledStream(), controlledStream()];
    let n = 0;
    configureTurnStore({
      fetcher: makeFetcher({
        conversations: { 7: NOT_FIRST },
        onQuery: () => streams[n++].response,
      }),
    });
    regenerate("7", ARGS);
    send("7", { question: "next" });
    streams[0].push(
      '{"t":"turn","user_message_id":13}\n{"t":"done","user_message_id":13,"assistant_message_id":14}\n'
    );
    streams[0].end();
    await vi.waitFor(() => expect(getSnapshot("7").live?.user.content).toBe("next"));
    streams[1].push('{"t":"done","user_message_id":15,"assistant_message_id":16}\n');
    streams[1].end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(2));

    // The regenerate's settled turn was replaced by the next one's.
    expect(getSnapshot("7").settled.userMessageId).toBe(15);
    expect(getSnapshot("7").hidden).toMatchObject({ fromRowId: 11, toRowId: 12, newUserId: 13 });

    coverRegenerate("7", [1, 2, 3]);
    expect(getSnapshot("7").hidden).not.toBe(null);
    coverRegenerate("7", [11, 13, 14]);
    expect(getSnapshot("7").hidden).toBe(null);
  });
});
