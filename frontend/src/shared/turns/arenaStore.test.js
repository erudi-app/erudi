// The Arena store owns the comparison: it streams with no page, takes the
// engine slot with the conversations (by arrival), keeps its own queue, and
// signals a comparison that ended out of sight.
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";

const { logMock, tracedFetchMock, getMock } = vi.hoisted(() => ({
  logMock: { log: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() },
  tracedFetchMock: vi.fn(),
  getMock: vi.fn(),
}));
vi.mock("../../utils/logger", () => ({
  createLogger: () => logMock,
  log: logMock,
}));
vi.mock("../../services/api/client", () => ({
  default: { get: getMock },
  tracedFetch: tracedFetchMock,
}));

import {
  getArenaSnapshot,
  getArenaStatus,
  initArena,
  onArenaEnded,
  removePanel,
  regeneratePanel,
  resetArenaStore,
  sendArena,
  setArenaViewing,
  stopArena,
  takeBackArena,
  takeQueuedArena,
  takeQueuedItem,
} from "./arenaStore";
import {
  configureTurnStore,
  getSnapshot as getChatSnapshot,
  resetTurnStore,
  send as sendChat,
} from "./turnStore";
import { isEngineBusy } from "./engineSlot";
import { rememberSuccessor } from "../modelSuccessors";
import { ARENA_DRAFT_KEY, resetComposerDrafts, takeRestores } from "../composerDrafts";

const enc = new TextEncoder();
const tick = () => new Promise((resolve) => setTimeout(resolve, 0));
const settle = async () => {
  for (let i = 0; i < 5; i += 1) {
    await tick();
  }
};

/** A streaming Response fed on demand; its pending read fails on abort. */
function controlledStream() {
  const queue = [];
  let waiting = null;
  let ended = false;
  let failure = null;
  const resolveWith = (chunk) => {
    const pending = waiting;
    waiting = null;
    pending.resolve(chunk);
  };
  const read = () =>
    new Promise((resolve, reject) => {
      if (failure) reject(failure);
      else if (queue.length) resolve(queue.shift());
      else if (ended) resolve({ done: true, value: undefined });
      else waiting = { resolve, reject };
    });
  return {
    response: { ok: true, body: { getReader: () => ({ read }) } },
    push(event) {
      const chunk = { done: false, value: enc.encode(`${JSON.stringify(event)}\n`) };
      if (waiting) resolveWith(chunk);
      else queue.push(chunk);
    },
    end() {
      ended = true;
      if (waiting) resolveWith({ done: true, value: undefined });
    },
    bindSignal(signal) {
      signal?.addEventListener("abort", () => {
        failure = Object.assign(new Error("Aborted"), { name: "AbortError" });
        if (waiting) {
          const pending = waiting;
          waiting = null;
          pending.reject(failure);
        }
      });
    },
  };
}

const MODELS = [
  { id: 1, name: "m1", supports_vision: false },
  { id: 2, name: "m2", supports_vision: false },
];

// Every Arena request gets its own controlled stream, by model id.
let streams;
// What GET /llms/local answers: the store re-reads it when a job starts.
let localModels;
const streamFor = (llmId) => streams.filter((s) => s.llmId === llmId);
const arenaCalls = () =>
  tracedFetchMock.mock.calls.filter(([url]) => String(url).includes("/arena/"));

const answers = () =>
  getArenaSnapshot().panels.map((panel) => {
    const last = panel.messages[panel.messages.length - 1];
    return last ? last.content : null;
  });

beforeEach(() => {
  resetTurnStore();
  resetArenaStore();
  resetComposerDrafts();
  streams = [];
  localModels = MODELS;
  tracedFetchMock.mockReset();
  tracedFetchMock.mockImplementation(async (url, options) => {
    const llmId = Number(String(url).match(/\/arena\/(\d+)\//)?.[1]);
    const stream = controlledStream();
    stream.llmId = llmId;
    stream.body = JSON.parse(options.body);
    stream.bindSignal(options.signal);
    streams.push(stream);
    return stream.response;
  });
  getMock.mockReset();
  getMock.mockImplementation(async (path) => (path === "/llms/local" ? localModels : {}));
  initArena(MODELS);
});
afterEach(() => {
  resetArenaStore();
  resetTurnStore();
});

describe("arenaStore", () => {
  it("runs a comparison on every panel with no page, through the engine slot", async () => {
    expect(getArenaSnapshot().panels.map((p) => p.selectedModel)).toEqual(["m1", "m2"]);
    sendArena({ question: "hello" });
    await settle();
    expect(isEngineBusy()).toBe(true);
    expect(getArenaStatus()).toBe("streaming");
    expect(arenaCalls()).toHaveLength(2);

    streamFor(1)[0].push({ t: "answer", text: "one" });
    streamFor(2)[0].push({ t: "answer", text: "two" });
    await settle();
    await new Promise((r) => setTimeout(r, 50));
    expect(answers()).toEqual(["one", "two"]);

    streamFor(1)[0].end();
    streamFor(2)[0].end();
    await settle();
    expect(getArenaSnapshot().running).toBe(false);
    expect(isEngineBusy()).toBe(false);
  });

  it("drops a panel's retracted narration from its answer, the final answer kept", async () => {
    sendArena({ question: "4 + 5 ?" });
    await settle();
    const stream = streamFor(1)[0];
    stream.push({ t: "answer", text: "Around " });
    stream.push({ t: "answer", text: "a thousand." });
    await settle();
    await new Promise((r) => setTimeout(r, 50));
    expect(answers()[0]).toBe("Around a thousand.");
    stream.push({ t: "answer_retracted", text: "Around a thousand." });
    await settle();
    expect(answers()[0]).toBe("");
    stream.push({ t: "answer", text: "Nine." });
    stream.push({ t: "someday" });
    await settle();
    await new Promise((r) => setTimeout(r, 50));
    expect(answers()[0]).toBe("Nine.");
    stream.end();
    streamFor(2)[0].end();
    await settle();
  });

  it("waits behind a chat turn sent before it, and a chat turn sent after it waits behind it", async () => {
    const chatStreams = [];
    const chatFetcher = vi.fn(async (url, options) => {
      if (!String(url).endsWith("/query")) {
        return { ok: true, json: async () => ({ messages: [{ id: 1 }], name: "x" }) };
      }
      const stream = controlledStream();
      stream.bindSignal(options?.signal);
      chatStreams.push(stream);
      return stream.response;
    });
    configureTurnStore({ fetcher: chatFetcher });

    // A chat turn first: the comparison waits.
    sendChat("c1", { question: "chat first" });
    await settle();
    expect(chatStreams).toHaveLength(1);
    sendArena({ question: "arena second" });
    await settle();
    expect(arenaCalls()).toHaveLength(0);
    expect(getArenaStatus()).toBe("queued");
    expect(isEngineBusy()).toBe(true);

    // Then a chat turn sent while the comparison waits: it goes after it.
    sendChat("c2", { question: "chat third" });
    await settle();

    chatStreams[0].push({ t: "done" });
    chatStreams[0].end();
    await settle();
    expect(arenaCalls()).toHaveLength(2);
    expect(chatStreams).toHaveLength(1);
    expect(getChatSnapshot("c2").status).toBe("queued");

    streams.forEach((s) => s.end());
    await settle();
    expect(chatStreams).toHaveLength(2);
    chatStreams[1].end();
    await settle();
  });

  it("stop ends every panel and keeps what was written", async () => {
    sendArena({ question: "q" });
    await settle();
    streamFor(1)[0].push({ t: "answer", text: "partial one" });
    streamFor(2)[0].push({ t: "answer", text: "partial two" });
    await settle();

    stopArena();
    await settle();

    expect(getArenaSnapshot().running).toBe(false);
    expect(answers()).toEqual(["partial one", "partial two"]);
    expect(getArenaSnapshot().panels.every((p) => !p.messages.at(-1).error)).toBe(true);
    expect(isEngineBusy()).toBe(false);
    // A stop is the user's: nothing to signal.
    expect(getArenaStatus()).toBe("idle");
  });

  it("an answer stopped before its first word says it was interrupted", async () => {
    sendArena({ question: "q" });
    await settle();
    stopArena();
    await settle();
    expect(getArenaSnapshot().panels.map((p) => p.messages.at(-1).interrupted)).toEqual([
      true,
      true,
    ]);
  });

  it("queues a prompt sent during a comparison in its own queue, never the chat's", async () => {
    sendArena({ question: "first" });
    await settle();
    sendArena({ question: "second", attachments: ["/docs/a.txt"] });
    await settle();

    expect(getArenaSnapshot().queue.map((q) => q.question)).toEqual(["second"]);
    expect(getArenaSnapshot().queue[0].attachmentNames).toEqual(["a.txt"]);
    expect(arenaCalls()).toHaveLength(2);
    expect(getChatSnapshot("c1").queue).toEqual([]);

    streams.forEach((s) => s.end());
    await settle();
    // The queued prompt runs when the comparison ends.
    expect(arenaCalls()).toHaveLength(4);
    expect(streams.slice(2).map((s) => s.body.question)).toEqual(["second", "second"]);
    expect(getArenaSnapshot().queue).toEqual([]);
    streams.slice(2).forEach((s) => s.end());
    await settle();
  });

  it("a chat message queued behind a chat turn never enters the Arena queue", async () => {
    const chatStreams = [];
    configureTurnStore({
      fetcher: vi.fn(async (url, options) => {
        if (!String(url).endsWith("/query")) {
          return { ok: true, json: async () => ({ messages: [{ id: 1 }], name: "x" }) };
        }
        const stream = controlledStream();
        stream.bindSignal(options?.signal);
        chatStreams.push(stream);
        return stream.response;
      }),
    });
    sendChat("c1", { question: "a" });
    await settle();
    sendChat("c1", { question: "b" });
    await settle();
    expect(getChatSnapshot("c1").queue).toHaveLength(1);
    expect(getArenaSnapshot().queue).toEqual([]);
    expect(getArenaStatus()).toBe("idle");
    chatStreams[0].end();
    await settle();
    chatStreams[1]?.end();
    await settle();
  });

  it("stop with prompts queued hands them back in order and sends nothing more", async () => {
    sendArena({ question: "running" });
    await settle();
    sendArena({ question: "q1", images: ["data:x"], imagePaths: ["/p/x.png"] });
    sendArena({ question: "q2", attachments: ["/docs/b.md"] });
    await settle();

    const taken = takeQueuedArena();
    stopArena();
    await settle();

    expect(taken).toEqual([
      { question: "q1", images: ["data:x"], imagePaths: ["/p/x.png"], attachments: [] },
      { question: "q2", images: [], imagePaths: [], attachments: ["/docs/b.md"] },
    ]);
    expect(getArenaSnapshot().queue).toEqual([]);
    expect(arenaCalls()).toHaveLength(2);
    expect(isEngineBusy()).toBe(false);
  });

  it("a queued prompt clicked leaves the queue and comes back", async () => {
    sendArena({ question: "running" });
    await settle();
    sendArena({ question: "edit me" });
    await settle();
    const [queued] = getArenaSnapshot().queue;
    expect(takeQueuedItem(queued.id)).toEqual({
      question: "edit me",
      images: [],
      imagePaths: [],
      attachments: [],
    });
    expect(getArenaSnapshot().queue).toEqual([]);
    streams.forEach((s) => s.end());
    await settle();
    expect(arenaCalls()).toHaveLength(2);
  });

  it("take back stops, removes the exchange from every panel and returns the prompt, then the queued ones", async () => {
    sendArena({ question: "earlier" });
    await settle();
    streams.forEach((s) => {
      s.push({ t: "answer", text: "kept" });
      s.end();
    });
    await settle();

    sendArena({
      question: "take me back",
      images: ["data:i"],
      imagePaths: ["/p/i.png"],
      attachments: ["/d/c.pdf"],
    });
    await settle();
    sendArena({ question: "queued after" });
    await settle();
    streams[2].push({ t: "answer", text: "half" });
    await settle();

    const taken = takeBackArena();
    await settle();

    expect(taken).toEqual([
      {
        question: "take me back",
        images: ["data:i"],
        imagePaths: ["/p/i.png"],
        attachments: ["/d/c.pdf"],
      },
      { question: "queued after", images: [], imagePaths: [], attachments: [] },
    ]);
    for (const panel of getArenaSnapshot().panels) {
      expect(panel.messages.map((m) => m.content)).toEqual(["earlier", "kept"]);
    }
    expect(getArenaSnapshot().running).toBe(false);
    expect(getArenaSnapshot().queue).toEqual([]);
    expect(arenaCalls()).toHaveLength(4);
    expect(isEngineBusy()).toBe(false);
  });

  it("regenerates one panel's answer to the last prompt, posting for that panel only", async () => {
    sendArena({ question: "compare", attachments: ["/d/x.txt"], images: ["data:img"] });
    await settle();
    streamFor(1)[0].push({ t: "answer", text: "first m1" });
    streamFor(2)[0].push({ t: "answer", text: "first m2" });
    streams.forEach((s) => s.end());
    await settle();

    const second = getArenaSnapshot().panels[1];
    regeneratePanel(second.id);
    await settle();

    expect(arenaCalls()).toHaveLength(3);
    const call = streams[2];
    expect(call.llmId).toBe(2);
    expect(call.body.question).toBe("compare");
    expect(call.body.attachments).toEqual(["/d/x.txt"]);
    expect(call.body.images).toEqual(["data:img"]);
    expect(isEngineBusy()).toBe(true);

    call.push({ t: "answer", text: "again m2" });
    call.end();
    await settle();
    await new Promise((r) => setTimeout(r, 50));

    expect(answers()).toEqual(["first m1", "again m2"]);
    // The replaced answer is gone; the question is not repeated.
    expect(getArenaSnapshot().panels[1].messages.map((m) => m.content)).toEqual([
      "compare",
      "again m2",
    ]);
    expect(isEngineBusy()).toBe(false);
  });

  it("marks a comparison that ended out of sight until the Arena is opened", async () => {
    setArenaViewing(false);
    sendArena({ question: "q" });
    await settle();
    streams.forEach((s) => s.end());
    await settle();
    expect(getArenaStatus()).toBe("done-unseen");

    setArenaViewing(true);
    expect(getArenaStatus()).toBe("idle");
  });

  it("marks a comparison where one panel failed as ready: the other panel answered", async () => {
    tracedFetchMock.mockImplementation(async (url) =>
      String(url).includes("/arena/2/")
        ? { ok: false, status: 500 }
        : { ok: true, body: { getReader: () => ({ read: async () => ({ done: true }) }) } }
    );
    setArenaViewing(false);
    sendArena({ question: "q" });
    await settle();
    expect(getArenaStatus()).toBe("done-unseen");
  });

  it("keeps an unseen outcome until a newer comparison's outcome replaces it", async () => {
    setArenaViewing(false);
    sendArena({ question: "first" });
    await settle();
    streams.forEach((s) => s.end());
    await settle();
    expect(getArenaStatus()).toBe("done-unseen");

    // A comparison the user stopped has no outcome: the unseen one stays.
    sendArena({ question: "stopped" });
    await settle();
    stopArena();
    await settle();
    expect(getArenaStatus()).toBe("done-unseen");

    // A newer outcome replaces it.
    tracedFetchMock.mockImplementation(async () => ({ ok: false, status: 500 }));
    sendArena({ question: "failing" });
    await settle();
    expect(getArenaStatus()).toBe("error-unseen");
  });

  it("stops its queue when a comparison fails in every panel, handing the prompts back", async () => {
    sendArena({ question: "fails" });
    await settle();
    sendArena({ question: "q1" });
    sendArena({ question: "q2", attachments: ["/d/a.txt"] });
    await settle();
    expect(getArenaSnapshot().queue).toHaveLength(2);

    tracedFetchMock.mockClear();
    streams.forEach((s) => s.push({ t: "error", text: "boom" }));
    streams.forEach((s) => s.end());
    await settle();

    expect(tracedFetchMock).not.toHaveBeenCalled();
    expect(getArenaSnapshot().queue).toEqual([]);
    // Both come back into the Arena's composer, in order.
    expect(takeRestores(ARENA_DRAFT_KEY)).toEqual([
      {
        text: "q1\n\nq2",
        images: [],
        imagePaths: [],
        attachments: [{ name: "a.txt", path: "/d/a.txt" }],
      },
    ]);
    expect(isEngineBusy()).toBe(false);
  });

  it("keeps its queue going when only some panels failed", async () => {
    sendArena({ question: "half fails" });
    await settle();
    sendArena({ question: "next" });
    await settle();
    streamFor(1)[0].push({ t: "error", text: "boom" });
    streams.forEach((s) => s.end());
    await settle();
    expect(arenaCalls()).toHaveLength(4);
    expect(takeRestores(ARENA_DRAFT_KEY)).toEqual([]);
    streams.slice(2).forEach((s) => s.end());
    await settle();
  });

  it("moves a panel whose model is gone to an available one, and never posts the dead id", async () => {
    // m1 is deleted while the Arena is not shown: the next run reads the
    // list again before it starts.
    localModels = [MODELS[1]];
    sendArena({ question: "q" });
    await settle();
    expect(getArenaSnapshot().panels.map((p) => p.selectedModel)).toEqual(["m2", "m2"]);
    expect(arenaCalls().map(([url]) => String(url))).toEqual([
      expect.stringContaining("/arena/2/"),
      expect.stringContaining("/arena/2/"),
    ]);
    streams.forEach((s) => s.end());
    await settle();
  });

  it("re-checks the panels' models when the Arena reads the list again", () => {
    initArena([MODELS[1]]);
    expect(getArenaSnapshot().panels.map((p) => p.selectedModel)).toEqual(["m2", "m2"]);
    initArena([]);
    expect(getArenaSnapshot().panels.map((p) => p.selectedModel)).toEqual(["", ""]);
  });

  it("moves a panel to the model an update replaced its own with", () => {
    rememberSuccessor(MODELS[1], 9);
    // Not at the panel's own place, which a panel without a successor takes.
    initArena([MODELS[0], { id: 4, name: "m4" }, { id: 9, name: "m2 new" }]);
    expect(getArenaSnapshot().panels.map((p) => p.selectedModel)).toEqual(["m1", "m2 new"]);
    initArena([MODELS[0], { id: 4, name: "m4" }]);
    expect(getArenaSnapshot().panels.map((p) => p.selectedModel)).toEqual(["m1", "m4"]);
  });

  it("lists a regenerate waiting behind a chat turn, and cancels it on click or on stop", async () => {
    sendArena({ question: "compare" });
    await settle();
    streams.forEach((s) => s.end());
    await settle();

    const chatStreams = [];
    configureTurnStore({
      fetcher: vi.fn(async (url, options) => {
        if (!String(url).endsWith("/query")) {
          return { ok: true, json: async () => ({ messages: [{ id: 1 }], name: "x" }) };
        }
        const stream = controlledStream();
        stream.bindSignal(options?.signal);
        chatStreams.push(stream);
        return stream.response;
      }),
    });
    sendChat("c1", { question: "chat holds the slot" });
    await settle();

    const second = getArenaSnapshot().panels[1];
    regeneratePanel(second.id);
    await settle();
    expect(getArenaSnapshot().queue).toEqual([
      expect.objectContaining({ kind: "regenerate", panelId: second.id, model: "m2" }),
    ]);
    // A click cancels it: nothing comes back into the composer.
    expect(takeQueuedItem(getArenaSnapshot().queue[0].id)).toBeNull();
    expect(getArenaSnapshot().queue).toEqual([]);

    // Stop cancels one too.
    regeneratePanel(second.id);
    await settle();
    expect(takeQueuedArena()).toEqual([]);
    expect(getArenaSnapshot().queue).toEqual([]);

    chatStreams[0].end();
    await settle();
    expect(arenaCalls()).toHaveLength(2);
    expect(isEngineBusy()).toBe(false);
  });

  it("tells who listens that a comparison ended, its panels in the order they finished", async () => {
    const ends = [];
    onArenaEnded((event) => ends.push({ ...event, status: getArenaStatus() }));
    sendArena({ question: "q" });
    await settle();
    streamFor(2)[0].push({ t: "answer", text: "second panel" });
    streamFor(2)[0].end();
    await settle();
    streamFor(1)[0].push({ t: "error", text: "[ERROR_MESSAGE_SYSTEM] boom" });
    streamFor(1)[0].end();
    await settle();
    expect(ends).toEqual([
      {
        outcome: "answered",
        queued: 0,
        answers: [
          { content: "second panel", failed: false },
          { content: "[ERROR_MESSAGE_SYSTEM] boom", failed: true },
        ],
        status: "done-unseen",
      },
    ]);
  });

  it("says a comparison failed when every panel failed, its queue handed back", async () => {
    tracedFetchMock.mockImplementation(async () => ({ ok: false, status: 500 }));
    const ends = [];
    onArenaEnded((event) => ends.push(event));
    sendArena({ question: "q" });
    sendArena({ question: "queued" });
    await settle();
    expect(ends[0]).toMatchObject({ outcome: "failed", queued: 0 });
  });

  it("says nothing of a comparison stopped or taken back", async () => {
    const listener = vi.fn();
    onArenaEnded(listener);
    sendArena({ question: "q" });
    await settle();
    stopArena();
    await settle();
    sendArena({ question: "again" });
    await settle();
    takeBackArena();
    await settle();
    expect(isEngineBusy()).toBe(false);
    expect(listener).not.toHaveBeenCalled();
  });

  it("says nothing of a regenerate whose panel was removed before it ran", async () => {
    sendArena({ question: "q" });
    await settle();
    streams.forEach((s) => s.end());
    await settle();
    const listener = vi.fn();
    onArenaEnded(listener);
    const [first] = getArenaSnapshot().panels;
    regeneratePanel(first.id);
    removePanel(first.id);
    await settle();
    expect(isEngineBusy()).toBe(false);
    expect(listener).not.toHaveBeenCalled();
  });

  it("keeps ending the comparison when a listener throws", async () => {
    onArenaEnded(() => {
      throw new Error("listener bug");
    });
    sendArena({ question: "q" });
    await settle();
    streams.forEach((s) => s.end());
    await settle();
    expect(getArenaSnapshot().running).toBe(false);
    expect(isEngineBusy()).toBe(false);
    expect(logMock.error).toHaveBeenCalledWith("An Arena-ended listener failed", expect.any(Error));
  });

  it("does not mark a comparison that ended while the Arena is shown", async () => {
    setArenaViewing(true);
    sendArena({ question: "q" });
    await settle();
    streams.forEach((s) => s.end());
    await settle();
    expect(getArenaStatus()).toBe("idle");
  });

  it("gives the panels built with no model the models found later", () => {
    resetArenaStore();
    initArena([]);
    expect(getArenaSnapshot().panels.map((p) => p.selectedModel)).toEqual(["", ""]);
    initArena(MODELS);
    expect(getArenaSnapshot().panels.map((p) => p.selectedModel)).toEqual(["m1", "m2"]);
  });

  it("keeps the panels when initialized again (the page comes back)", async () => {
    sendArena({ question: "q" });
    await settle();
    const before = getArenaSnapshot().panels;
    initArena(MODELS);
    expect(getArenaSnapshot().panels).toBe(before);
    streams.forEach((s) => s.end());
    await settle();
  });
});
