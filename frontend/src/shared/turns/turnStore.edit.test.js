// The gestures of 1.5.0 in the turn store: an edit is a turn whose request
// names the edited message and carries its new content; a refusal or a
// failure keeps nothing of it and hands the edited content back to the
// composer; the take-back of a finished exchange removes it by its turn name
// and says what the backend answered. The refusal lists follow the backend:
// `summarized_zone` refuses an edit and a regenerate, `not_last_turn` only
// ever refuses a take-back.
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
  beginConversationDelete,
  cancelQueuedRewrite,
  conversationDeleteFailed,
  clearEditNotice,
  configureTurnStore,
  edit,
  EDIT_REFUSALS,
  getSnapshot,
  regenerate,
  REGENERATE_REFUSALS,
  resetTurnStore,
  send,
  stop,
  takeBackLast,
  returnQueued,
} from "./turnStore";
import { resetComposerDrafts, takeRestores } from "../composerDrafts";
import { ERROR_SENTINEL } from "../../utils/messageContent";

const enc = new TextEncoder();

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
  let rejectWaiting = null;
  let failure = null;
  const read = () =>
    new Promise((resolve, reject) => {
      if (failure) reject(failure);
      else if (queue.length) resolve(queue.shift());
      else if (ended) resolve({ done: true, value: undefined });
      else {
        waiting = resolve;
        rejectWaiting = reject;
      }
    });
  // Real fetch rejects a pending read when the request's signal aborts.
  const bindSignal = (signal) =>
    signal?.addEventListener("abort", () => {
      failure = Object.assign(new Error("Aborted"), { name: "AbortError" });
      if (waiting) {
        waiting = null;
        rejectWaiting(failure);
      }
    });
  // The connection drops: the pending read rejects.
  const fail = (error) => {
    failure = error;
    if (waiting) {
      waiting = null;
      rejectWaiting(error);
    }
  };
  return {
    response: { ok: true, body: { getReader: () => ({ read }) } },
    push,
    end,
    fail,
    bindSignal,
  };
}

const jsonResponse = (data, status = 200) => ({
  ok: status < 400,
  status,
  json: async () => data,
});

function makeFetcher({ onQuery, onRetract }) {
  const calls = [];
  const fetcher = vi.fn(async (url, options = {}) => {
    const u = String(url);
    calls.push({ url: u, options });
    if (/conversations\/\w+\/query/.test(u)) return onQuery(options);
    if (/\/turns\/[^/]+\/retract$/.test(u)) return onRetract(u, options);
    if (/conversations\/\w+$/.test(u)) {
      return jsonResponse({ id: 7, name: "Named chat", messages: [{ id: 1 }] });
    }
    return jsonResponse([]);
  });
  fetcher.calls = calls;
  return fetcher;
}

const bodyOf = (fetcher) =>
  JSON.parse(fetcher.calls.find((c) => c.url.endsWith("/query")).options.body);

const EDIT = {
  editOfMessageId: 13,
  question: "the corrected message",
  images: ["data:image/png;base64,AAAA"],
  imagePaths: ["/pics/a.png"],
  attachments: ["/docs/report.pdf"],
  baselineRowId: 16,
};

beforeEach(() => {
  resetTurnStore();
  resetComposerDrafts();
  logMock.error.mockClear();
  logMock.info.mockClear();
  logMock.warn.mockClear();
});
afterEach(() => {
  resetTurnStore();
});

describe("the refusal lists", () => {
  it("a regenerate is refused summarized_zone, never not_last_turn any more", () => {
    expect([...REGENERATE_REFUSALS].sort()).toEqual([
      "history_unclear",
      "nothing_to_regenerate",
      "summarized_zone",
      "turn_in_progress",
    ]);
  });

  it("an edit has its own reasons", () => {
    expect([...EDIT_REFUSALS].sort()).toEqual([
      "history_unclear",
      "nothing_to_edit",
      "summarized_zone",
      "turn_in_progress",
    ]);
  });

  it("a 409 summarized_zone on a regenerate is a notice and an INFO record, never an ERROR", async () => {
    configureTurnStore({
      fetcher: makeFetcher({
        onQuery: () => jsonResponse({ error: { detail: { reason: "summarized_zone" } } }, 409),
      }),
    });
    regenerate("7", { userMessageId: 11, question: "hi", baselineRowId: 12 });
    await vi.waitFor(() => expect(getSnapshot("7").regenerateNotice).toBe("summarized_zone"));
    expect(logMock.error).not.toHaveBeenCalled();
    expect(logMock.info).toHaveBeenCalled();
  });
});

describe("turnStore.edit", () => {
  it("posts the edited content with the edited message's id and a fresh turn name", async () => {
    const ctrl = controlledStream();
    const fetcher = makeFetcher({ onQuery: () => ctrl.response });
    configureTurnStore({ fetcher });

    edit("7", EDIT);
    await vi.waitFor(() => expect(fetcher.calls.some((c) => c.url.endsWith("/query"))).toBe(true));

    const body = bodyOf(fetcher);
    expect(body).toEqual({
      edit_of_message_id: 13,
      question: "the corrected message",
      images: ["data:image/png;base64,AAAA"],
      image_paths: ["/pics/a.png"],
      attachments: ["/docs/report.pdf"],
      client_turn_id: expect.stringMatching(/^[0-9a-f-]{36}$/),
    });
    // Never a first exchange: no probe, no title.
    expect(fetcher.calls.some((c) => c.url.includes("generate_title"))).toBe(false);
    ctrl.push('{"t":"done"}\n');
    ctrl.end();
    await vi.waitFor(() => expect(getSnapshot("7").live).toBe(null));
  });

  it("hides the edited message and everything after it, and shows the new message streaming", async () => {
    const ctrl = controlledStream();
    configureTurnStore({ fetcher: makeFetcher({ onQuery: () => ctrl.response }) });

    edit("7", EDIT);
    await vi.waitFor(() => expect(getSnapshot("7").live).not.toBe(null));
    expect(getSnapshot("7").hidden).toMatchObject({ fromRowId: 13, toRowId: 16 });
    expect(getSnapshot("7").live.user.content).toBe("the corrected message");
    expect(getSnapshot("7").live.user.attachmentNames).toEqual(["report.pdf"]);
    expect(getSnapshot("7").live.rewrite).toBe(true);

    ctrl.push('{"t":"turn","user_message_id":17}\n{"t":"answer","text":"new"}\n');
    ctrl.push('{"t":"done","user_message_id":17,"assistant_message_id":18}\n');
    ctrl.end();
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));
    expect(getSnapshot("7").hidden).toMatchObject({ fromRowId: 13, newUserId: 17 });
    expect(getSnapshot("7").settled.userMessageId).toBe(17);
    expect(takeRestores("7")).toEqual([]);
  });

  it.each(["nothing_to_edit", "summarized_zone", "turn_in_progress", "history_unclear"])(
    "a refusal on the stream (%s) keeps nothing and hands the edited content back",
    async (reason) => {
      const ctrl = controlledStream();
      configureTurnStore({ fetcher: makeFetcher({ onQuery: () => ctrl.response }) });

      edit("7", EDIT);
      await vi.waitFor(() => expect(getSnapshot("7").live).not.toBe(null));
      ctrl.push(`{"t":"error","text":"${ERROR_SENTINEL} refused","refused":"${reason}"}\n`);
      ctrl.push('{"t":"done","user_message_id":null,"assistant_message_id":null}\n');
      ctrl.end();
      await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(1));

      const snapshot = getSnapshot("7");
      expect(snapshot.settled).toBe(null);
      expect(snapshot.hidden).toBe(null);
      expect(snapshot.editNotice).toBe(reason);
      expect(takeRestores("7")).toEqual([
        {
          text: "the corrected message",
          images: ["data:image/png;base64,AAAA"],
          imagePaths: ["/pics/a.png"],
          attachments: [{ name: "report.pdf", path: "/docs/report.pdf" }],
        },
      ]);
      expect(logMock.error).not.toHaveBeenCalled();
      clearEditNotice("7");
      expect(getSnapshot("7").editNotice).toBe(null);
    }
  );

  it("a 409 pre-check is the same refusal", async () => {
    configureTurnStore({
      fetcher: makeFetcher({
        onQuery: () => jsonResponse({ error: { detail: { reason: "summarized_zone" } } }, 409),
      }),
    });
    edit("7", EDIT);
    await vi.waitFor(() => expect(getSnapshot("7").editNotice).toBe("summarized_zone"));
    expect(takeRestores("7")).toHaveLength(1);
    expect(logMock.error).not.toHaveBeenCalled();
  });

  it("a server failure keeps nothing, says it failed and hands the content back", async () => {
    configureTurnStore({
      fetcher: makeFetcher({ onQuery: () => jsonResponse({}, 500) }),
    });
    edit("7", EDIT);
    await vi.waitFor(() => expect(getSnapshot("7").editNotice).toBe("failed"));
    expect(getSnapshot("7").settled).toBe(null);
    expect(takeRestores("7")).toHaveLength(1);
  });

  it("waits behind another conversation's answer, and Stop hands the edit back", async () => {
    const other = controlledStream();
    configureTurnStore({ fetcher: makeFetcher({ onQuery: () => other.response }) });
    send("8", { question: "other" });
    await vi.waitFor(() => expect(getSnapshot("8").live).not.toBe(null));

    edit("7", EDIT);
    expect(getSnapshot("7").queue).toEqual([
      expect.objectContaining({ edit: true, regenerate: false, rewriteOf: 13 }),
    ]);
    expect(returnQueued("7")).toBe(1);
    expect(takeRestores("7")).toEqual([
      {
        text: "the corrected message",
        images: ["data:image/png;base64,AAAA"],
        imagePaths: ["/pics/a.png"],
        attachments: [{ name: "report.pdf", path: "/docs/report.pdf" }],
      },
    ]);
    other.push('{"t":"done"}\n');
    other.end();
    await vi.waitFor(() => expect(getSnapshot("8").live).toBe(null));
  });

  it("a waiting edit cancelled from the thread comes back for the composer", async () => {
    const other = controlledStream();
    configureTurnStore({ fetcher: makeFetcher({ onQuery: () => other.response }) });
    send("8", { question: "other" });
    await vi.waitFor(() => expect(getSnapshot("8").live).not.toBe(null));
    edit("7", EDIT);

    expect(cancelQueuedRewrite("7")).toEqual([
      expect.objectContaining({ question: "the corrected message" }),
    ]);
    expect(getSnapshot("7").queue).toEqual([]);
    other.push('{"t":"done"}\n');
    other.end();
    await vi.waitFor(() => expect(getSnapshot("8").live).toBe(null));
  });

  it("a stream cut before the backend named the turn may have changed nothing: unsure, content back", async () => {
    const ctrl = controlledStream();
    configureTurnStore({ fetcher: makeFetcher({ onQuery: () => ctrl.response }) });
    edit("7", EDIT);
    await vi.waitFor(() => expect(getSnapshot("7").live).not.toBe(null));
    ctrl.fail(new TypeError("network error"));
    await vi.waitFor(() => expect(getSnapshot("7").live).toBe(null));
    expect(getSnapshot("7").editNotice).toBe("unsure");
    expect(getSnapshot("7").hidden).toBe(null);
    expect(takeRestores("7")).toHaveLength(1);
  });

  it("stopped by the user once named, it stays like any stopped turn: nothing comes back", async () => {
    const ctrl = controlledStream();
    configureTurnStore({
      fetcher: makeFetcher({
        onQuery: (options) => {
          ctrl.bindSignal(options.signal);
          return ctrl.response;
        },
      }),
    });
    edit("7", EDIT);
    await vi.waitFor(() => expect(getSnapshot("7").live).not.toBe(null));
    ctrl.push('{"t":"turn","user_message_id":17}\n');
    await vi.waitFor(() => expect(getSnapshot("7").live.userMessageId).toBe(17));
    stop("7");
    await vi.waitFor(() => expect(getSnapshot("7").live).toBe(null));
    expect(getSnapshot("7").editNotice).toBe(null);
    expect(takeRestores("7")).toEqual([]);
  });
});

describe("turnStore.takeBackLast", () => {
  const TARGET = { clientTurnId: "turn-13", fromRowId: 13 };

  it("retracts the named turn, dims its rows meanwhile, and says the backend removed it", async () => {
    let answer;
    const fetcher = makeFetcher({
      onRetract: () =>
        new Promise((resolve) => {
          answer = resolve;
        }),
    });
    configureTurnStore({ fetcher });

    const pending = takeBackLast("7", TARGET);
    expect(getSnapshot("7").takingBack).toEqual({ fromRowId: 13 });
    answer(jsonResponse({ removed: true, title_reset: false }));
    const result = await pending;

    expect(result).toEqual({ removed: true, refused: null, failed: false });
    const call = fetcher.calls.find((c) => c.url.endsWith("/retract"));
    expect(call.url).toMatch(/conversations\/7\/turns\/turn-13\/retract$/);
    expect(call.options.method).toBe("POST");
    expect(getSnapshot("7").takingBack).toBe(null);
    // The page reads the rows again.
    expect(getSnapshot("7").endedSeq).toBe(1);
  });

  it("a message sent meanwhile waits for the answer", async () => {
    let answer;
    const ctrl = controlledStream();
    const fetcher = makeFetcher({
      onRetract: () =>
        new Promise((resolve) => {
          answer = resolve;
        }),
      onQuery: () => ctrl.response,
    });
    configureTurnStore({ fetcher });

    const pending = takeBackLast("7", TARGET);
    send("7", { question: "next" });
    await Promise.resolve();
    expect(fetcher.calls.some((c) => c.url.endsWith("/query"))).toBe(false);
    answer(jsonResponse({ removed: true, title_reset: false }));
    await pending;
    await vi.waitFor(() => expect(fetcher.calls.some((c) => c.url.endsWith("/query"))).toBe(true));
    ctrl.push('{"t":"done"}\n');
    ctrl.end();
  });

  it.each(["summarized_zone", "not_last_turn"])(
    "a 409 (%s) is a refusal: nothing removed, an INFO record",
    async (reason) => {
      configureTurnStore({
        fetcher: makeFetcher({
          onRetract: () => jsonResponse({ error: { detail: { reason } } }, 409),
        }),
      });
      const result = await takeBackLast("7", TARGET);
      expect(result).toEqual({ removed: false, refused: reason, failed: false });
      expect(logMock.error).not.toHaveBeenCalled();
      expect(logMock.warn).not.toHaveBeenCalled();
      expect(logMock.info).toHaveBeenCalled();
    }
  );

  it("a lost connection is a failure, a WARNING", async () => {
    configureTurnStore({
      fetcher: makeFetcher({
        onRetract: () => {
          throw new Error("network down");
        },
      }),
    });
    const result = await takeBackLast("7", TARGET);
    expect(result).toEqual({ removed: false, refused: null, failed: true });
    expect(logMock.warn).toHaveBeenCalled();
    expect(logMock.error).not.toHaveBeenCalled();
  });

  it("does nothing while the conversation has a turn or a take-back in flight", async () => {
    let answer;
    configureTurnStore({
      fetcher: makeFetcher({
        onRetract: () =>
          new Promise((resolve) => {
            answer = resolve;
          }),
      }),
    });
    const first = takeBackLast("7", TARGET);
    expect(await takeBackLast("7", TARGET)).toBe(null);
    answer(jsonResponse({ removed: true, title_reset: false }));
    await first;
  });

  it("does nothing while the conversation is being deleted", async () => {
    const fetcher = makeFetcher({
      onRetract: () => jsonResponse({ removed: true, title_reset: false }),
    });
    configureTurnStore({ fetcher });
    await takeBackLast("7", TARGET);
    beginConversationDelete("7");
    expect(await takeBackLast("7", TARGET)).toBe(null);
    expect(fetcher.calls.filter((c) => c.url.endsWith("/retract"))).toHaveLength(1);
    conversationDeleteFailed("7");
  });

  it("an emptied conversation is titled again at its next first message", async () => {
    const titles = [];
    const ctrl = controlledStream();
    const fetcher = vi.fn(async (url, options = {}) => {
      const u = String(url);
      if (u.endsWith("/retract")) return jsonResponse({ removed: true, title_reset: true });
      if (u.includes("generate_title")) {
        titles.push(u);
        return { ok: true, body: { getReader: () => ({ read: async () => ({ done: true }) }) } };
      }
      if (u.endsWith("/query")) return ctrl.response;
      if (/conversations\/7$/.test(u)) {
        return jsonResponse({ id: 7, name: "New Conversation", messages: [] });
      }
      return jsonResponse([], 200, options);
    });
    configureTurnStore({ fetcher });
    await takeBackLast("7", TARGET);
    send("7", { question: "again" });
    await vi.waitFor(() => expect(titles).toHaveLength(1));
    ctrl.push('{"t":"done"}\n');
    ctrl.end();
  });
});
