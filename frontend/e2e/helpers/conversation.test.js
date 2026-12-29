/**
 * The conversation helpers of the chat, queue and error specs: the mirror
 * wait against a fake backend whose queue rows appear late, and the readings
 * of the inference mock's journal and of the window.
 */
import { describe, expect, it } from "vitest";
import {
  PENDING_NOTE_OPENING,
  carrierText,
  conversationIdFromUrl,
  plainNumbers,
  queuedIds,
  sendFromComposer,
  startConversation,
  turnRequests,
  waitForMirror,
} from "./conversation";

// A backend whose `GET /conversations/{id}/queue` answers the rows in
// `rows()`, read anew at every call.
function fakeQueueApi(rows) {
  const calls = [];
  return {
    calls,
    get: async (path) => {
      calls.push(path);
      return rows();
    },
  };
}

const row = (queueId, question = "q") => ({ queue_id: queueId, question, position: 0 });

describe("waitForMirror", () => {
  it("answers the rows once every queued message has its row", async () => {
    const api = fakeQueueApi(() => [row("a"), row("b")]);
    const rows = await waitForMirror(api, 7, ["a", "b"], { timeoutMs: 1000, intervalMs: 10 });
    expect(rows.map((r) => r.queue_id)).toEqual(["a", "b"]);
    expect(api.calls[0]).toBe("/conversations/7/queue");
  });

  it("waits for a mirror that is written late, and does not fail", async () => {
    // The page posts each row on its own, after the message shows as queued:
    // the first reads see none, then one, then both.
    let reads = 0;
    const api = fakeQueueApi(() => {
      reads += 1;
      if (reads < 3) return [];
      if (reads < 5) return [row("a")];
      return [row("a"), row("b")];
    });
    const rows = await waitForMirror(api, 7, ["a", "b"], { timeoutMs: 2000, intervalMs: 10 });
    expect(rows.map((r) => r.queue_id)).toEqual(["a", "b"]);
    expect(reads).toBeGreaterThanOrEqual(5);
  });

  it("keeps waiting through a read that fails", async () => {
    let reads = 0;
    const api = {
      get: async () => {
        reads += 1;
        if (reads === 1) throw new Error("HTTP 503");
        return [row("a")];
      },
    };
    const rows = await waitForMirror(api, 7, ["a"], { timeoutMs: 1000, intervalMs: 10 });
    expect(rows).toHaveLength(1);
  });

  it("names the rows still missing when the mirror never comes", async () => {
    const api = fakeQueueApi(() => [row("a")]);
    await expect(
      waitForMirror(api, 7, ["a", "b"], { timeoutMs: 100, intervalMs: 10 })
    ).rejects.toThrow(/conversation 7.*b/);
  });

  it("refuses to wait for nothing", async () => {
    await expect(
      waitForMirror(
        fakeQueueApi(() => []),
        7,
        []
      )
    ).rejects.toThrow(/queue id/);
    await expect(
      waitForMirror(
        fakeQueueApi(() => []),
        7,
        [null]
      )
    ).rejects.toThrow(/queue id/);
  });
});

describe("conversationIdFromUrl", () => {
  it("reads the id of the conversation the window shows", () => {
    expect(conversationIdFromUrl("file:///app/index.html#/erudi/conversations/42")).toBe(42);
    expect(conversationIdFromUrl("http://localhost/#/erudi/conversations/7?x=1")).toBe(7);
  });

  it("answers null anywhere else", () => {
    expect(conversationIdFromUrl("file:///app/index.html#/erudi/chat")).toBeNull();
    expect(conversationIdFromUrl("file:///app/index.html#/erudi/conversations/new")).toBeNull();
  });
});

describe("carrierText", () => {
  const user = (content) => ({ role: "user", content });

  it("is the last user message that carries a directive (the mock's reading rule)", () => {
    const body = {
      messages: [
        { role: "system", content: "be brief" },
        user("first [MOCK:tokens=2]"),
        { role: "assistant", content: "tok1 tok2" },
        user("second [MOCK:think]"),
      ],
    };
    expect(carrierText(body)).toBe("second [MOCK:think]");
  });

  it("skips a later user message without a directive", () => {
    const body = { messages: [user("q1 [MOCK:tokens=1]"), user("slipped in")] };
    expect(carrierText(body)).toBe("q1 [MOCK:tokens=1]");
  });

  it("skips the directives the note after a slipped message quotes", () => {
    const noted = `slipped in\n\n${PENDING_NOTE_OPENING} ...\n1. q1 [MOCK:tokens=1]]`;
    const body = { messages: [user("q1 [MOCK:tokens=1]"), user(noted)] };
    expect(carrierText(body)).toBe("q1 [MOCK:tokens=1]");
  });

  it("reads a noted message without the blank lines before the note", () => {
    const noted = `q2 [MOCK:tokens=1]\n\n${PENDING_NOTE_OPENING} ...]`;
    expect(carrierText({ messages: [user(noted)] })).toBe("q2 [MOCK:tokens=1]");
  });

  it("reads the text parts of a multimodal message", () => {
    const body = {
      messages: [
        user([
          { type: "text", text: "look [MOCK:tokens=1]" },
          { type: "image_url", image_url: { url: "data:" } },
        ]),
      ],
    };
    expect(carrierText(body)).toBe("look [MOCK:tokens=1]");
  });

  it("is null without a carrier", () => {
    expect(carrierText({ messages: [user("ping")] })).toBeNull();
    expect(carrierText({})).toBeNull();
  });
});

describe("turnRequests", () => {
  const journal = [
    { t: 1, event: "spawn", mode: "llama" },
    { t: 2, event: "request", path: "/v1/chat/completions", plan: "ping", body: {} },
    { t: 3, event: "request", path: "/v1/chat/completions", plan: "title", body: {} },
    { t: 4, event: "request", path: "/v1/chat/completions", plan: "text", body: { n: 1 } },
    { t: 5, event: "response", plan: "text", status: 200 },
    { t: 6, mock: "hf", event: "request", path: "/api/models", status: 200 },
    { t: 7, event: "request", path: "/v1/chat/completions", plan: "oom", body: { n: 2 } },
    { t: 8, event: "request", path: "/v1/chat/completions", plan: "summary", body: {} },
  ];

  it("keeps the chat mock's turn requests, in order, without the probes, titles and summaries", () => {
    expect(turnRequests(journal).map((r) => r.body.n)).toEqual([1, 2]);
  });
});

// A window with the testids the drivers use: the composer turns enabled after
// `enabledAfter` reads; Enter empties it and, `navigatesTo` set, the window
// moves to that conversation.
function fakeWindow({ enabledAfter = 0, navigatesTo = null, queued = [] } = {}) {
  const events = [];
  let hash = "#/erudi/models";
  let value = "";
  let enabledReads = 0;
  const box = {
    isEnabled: async () => (enabledReads += 1) > enabledAfter,
    fill: async (text) => {
      events.push(["fill", text]);
      value = text;
    },
    press: async (key) => {
      events.push(["press", key]);
      if (key === "Enter") {
        value = "";
        if (navigatesTo !== null) hash = `#/erudi/conversations/${navigatesTo}`;
      }
    },
    inputValue: async () => value,
  };
  const bubbles = {
    count: async () => queued.length,
    nth: (i) => ({ getAttribute: async (name) => (name === "data-queue-id" ? queued[i] : null) }),
  };
  return {
    events,
    url: () => `file:///app/index.html${hash}`,
    evaluate: async (fn, arg) => {
      const window = { location: { hash } };
      globalThis.window = window;
      try {
        fn(arg);
      } finally {
        delete globalThis.window;
      }
      hash = window.location.hash;
      events.push(["hash", hash]);
    },
    getByTestId: (id) => {
      if (id === "loading-screen") return { waitFor: async () => events.push(["loaded"]) };
      if (id === "composer-input") return box;
      if (id === "queued-message") return bubbles;
      throw new Error(`no ${id} in the fake window`);
    },
  };
}

describe("the window drivers", () => {
  it("start a conversation with the model asked for and answer its id", async () => {
    const page = fakeWindow({ enabledAfter: 2, navigatesTo: 31 });
    const id = await startConversation(page, 5, "hello [MOCK:tokens=2]");
    expect(id).toBe(31);
    expect(page.events).toEqual([
      ["loaded"],
      ["hash", "#/erudi/chat?model=5"],
      ["fill", "hello [MOCK:tokens=2]"],
      ["press", "Enter"],
    ]);
  });

  it("send from the composer once it takes text, and wait for it to empty", async () => {
    const page = fakeWindow();
    await sendFromComposer(page, "next [MOCK:tokens=1]");
    expect(page.events).toEqual([
      ["fill", "next [MOCK:tokens=1]"],
      ["press", "Enter"],
    ]);
  });

  it("read the queued bubbles' mirror names, top to bottom", async () => {
    expect(await queuedIds(fakeWindow({ queued: ["a", "b"] }))).toEqual(["a", "b"]);
  });
});

describe("plainNumbers", () => {
  it("drops the group separators of every locale the app speaks", () => {
    expect(plainNumbers("about 4,097 tokens; the window holds 4,096")).toBe(
      "about 4097 tokens; the window holds 4096"
    );
    expect(plainNumbers("environ 4\u202f097 tokens")).toBe("environ 4097 tokens");
    expect(plainNumbers("unos 4.097 tokens")).toBe("unos 4097 tokens");
    expect(plainNumbers("1\u00a0234\u00a0567")).toBe("1234567");
  });

  it("leaves other numbers and punctuation alone", () => {
    expect(plainNumbers("2, 3 and 4.5")).toBe("2, 3 and 4.5");
  });
});
