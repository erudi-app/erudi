// An answer that pauses on a permission card: the conversation waits for the
// user (status, held queue, announcement), the card's answer is a turn of the
// conversation that continues the paused row, and Stop refuses the card.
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
  answerApproval,
  approvalReadMark,
  configureTurnStore,
  getSnapshot,
  getStatuses,
  onTurnEnded,
  reconcileQueue,
  resetTurnStore,
  send,
  setPendingApproval,
  stop,
  stopApproval,
  syncApprovalsFromList,
} from "./turnStore";

const enc = new TextEncoder();

/** A Response whose body yields the given NDJSON lines, then ends. */
const linesResponse = (events) => {
  const chunks = events.map((e) => ({ done: false, value: enc.encode(`${JSON.stringify(e)}\n`) }));
  return {
    ok: true,
    body: {
      getReader: () => ({
        read: async () => chunks.shift() ?? { done: true, value: undefined },
      }),
    },
  };
};

/** A streaming Response fed on demand; its read rejects when aborted. */
function controlledStream() {
  const queue = [];
  let waiting = null;
  let reject = null;
  const read = () =>
    new Promise((resolve, fail) => {
      if (queue.length) resolve(queue.shift());
      else {
        waiting = resolve;
        reject = fail;
      }
    });
  return {
    response: { ok: true, body: { getReader: () => ({ read }) } },
    push: (event) => {
      const chunk = { done: false, value: enc.encode(`${JSON.stringify(event)}\n`) };
      if (waiting) {
        const resolve = waiting;
        waiting = null;
        resolve(chunk);
      } else queue.push(chunk);
    },
    end: () => waiting?.({ done: true, value: undefined }),
    bind: (signal) =>
      signal?.addEventListener("abort", () =>
        reject?.(Object.assign(new Error("Aborted"), { name: "AbortError" }))
      ),
  };
}

const refusal = (reason, status = 409) => ({
  ok: false,
  status,
  json: async () => ({ error: { type: "CONFLICT", detail: { reason } } }),
});

const CALL = {
  tool_call_id: "c1",
  tool: "web_search",
  tool_key: "web_search",
  args: { query: "q" },
  explanation: { key: "web_search", params: { query: "q" } },
};
const REQUEST = { t: "approval_request", approval_id: "ap-1", mode: "ask", calls: [CALL] };
const PAUSED = [
  { t: "turn", user_message_id: 10, client_turn_id: "x" },
  { t: "thinking", text: "I should search." },
  REQUEST,
  { t: "done", user_message_id: 10, assistant_message_id: 11 },
];

const detail = { id: 7, name: "Named", messages: [{ id: 1, sender: "user", content: "earlier" }] };
const PENDING_CARD = { approval_id: "ap-1", assistant_message_id: 11, mode: "ask", calls: [CALL] };

function makeFetcher(routes) {
  const calls = [];
  const fetcher = vi.fn(async (url, options = {}) => {
    const u = String(url);
    calls.push({ url: u, options });
    for (const [pattern, answer] of routes) {
      if (u.includes(pattern)) return answer(options, u);
    }
    if (/conversations\/\w+$/.test(u)) return { ok: true, json: async () => detail };
    return { ok: true, json: async () => [] };
  });
  fetcher.calls = calls;
  return fetcher;
}

const bodyOf = (fetcher, pattern) =>
  JSON.parse(fetcher.calls.find((c) => c.url.includes(pattern)).options.body);

async function pausedConversation(extraRoutes = []) {
  const fetcher = makeFetcher([["/query", () => linesResponse(PAUSED)], ...extraRoutes]);
  configureTurnStore({ fetcher });
  send("7", { question: "search it" });
  await vi.waitFor(() => expect(getSnapshot("7").status).toBe("approval"));
  return fetcher;
}

beforeEach(() => {
  resetTurnStore();
  logMock.error.mockClear();
  logMock.info.mockClear();
});
afterEach(() => resetTurnStore());

describe("an answer paused on a card", () => {
  it("waits for the user: the card, its status and the announcement", async () => {
    const ended = vi.fn();
    onTurnEnded(ended);
    await pausedConversation();
    const snapshot = getSnapshot("7");
    expect(snapshot.pendingApproval).toEqual({
      approval_id: "ap-1",
      assistant_message_id: 11,
      mode: "ask",
      calls: [CALL],
    });
    expect(snapshot.settled.assistant.trace.map((e) => e.t)).toEqual([
      "thinking",
      "approval_request",
    ]);
    expect(getStatuses().get("7")).toMatchObject({ status: "approval", approvalKnown: true });
    expect(ended).toHaveBeenCalledWith(expect.objectContaining({ id: "7", outcome: "approval" }));
  });

  it("holds the conversation's queued messages until the card's answer has ended", async () => {
    let queries = 0;
    const resumed = controlledStream();
    const fetcher = makeFetcher([
      [
        "/query",
        () => {
          queries += 1;
          return linesResponse(
            queries === 1 ? PAUSED : [{ t: "answer", text: "next" }, { t: "done" }]
          );
        },
      ],
      [
        "/approvals/ap-1",
        (options) => {
          resumed.bind(options.signal);
          return resumed.response;
        },
      ],
    ]);
    configureTurnStore({ fetcher });
    send("7", { question: "search it" });
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("approval"));

    expect(send("7", { question: "queued meanwhile" })).toBe("queuedHere");
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(queries).toBe(1);
    expect(getSnapshot("7").queue).toHaveLength(1);

    answerApproval("7", { approvalId: "ap-1", answer: "allow_once", priorTrace: [REQUEST] });
    await vi.waitFor(() => expect(getSnapshot("7").live?.resume?.approvalId).toBe("ap-1"));
    expect(queries).toBe(1);
    resumed.push({ t: "turn", user_message_id: 10, client_turn_id: null, resumed: true });
    resumed.push({ t: "answer", text: "Found." });
    resumed.push({ t: "done", user_message_id: 10, assistant_message_id: 11 });
    resumed.end();
    await vi.waitFor(() => expect(queries).toBe(2));
  });
});

describe("answerApproval", () => {
  it("sends the answer and reads the stream as a turn that continues the paused row", async () => {
    const ended = vi.fn();
    onTurnEnded(ended);
    const resumed = controlledStream();
    const fetcher = await pausedConversation([
      [
        "/approvals/ap-1",
        (options) => {
          resumed.bind(options.signal);
          return resumed.response;
        },
      ],
    ]);
    const prior = [{ t: "thinking", text: "I should search." }, REQUEST];

    expect(
      answerApproval("7", {
        approvalId: "ap-1",
        answer: "refuse",
        reason: "not now",
        priorTrace: prior,
      })
    ).toBe(true);
    // A second click while the first is on its way sends nothing.
    expect(answerApproval("7", { approvalId: "ap-1", answer: "allow_once" })).toBe(false);
    expect(getSnapshot("7").deciding).toBe("ap-1");

    await vi.waitFor(() => expect(getSnapshot("7").live).not.toBe(null));
    expect(bodyOf(fetcher, "/approvals/ap-1")).toEqual({ decision: "refuse", reason: "not now" });
    const live = getSnapshot("7").live;
    expect(live.resume).toEqual({ approvalId: "ap-1", assistantMessageId: 11, priorTrace: prior });
    expect(live.rewrite).toBe(true);
    expect(getSnapshot("7").pendingApproval).toBe(null);

    const decided = {
      t: "approval_decision",
      approval_id: "ap-1",
      decision: "refused",
      by: "user",
      scope: null,
      reason: "not now",
    };
    resumed.push({ t: "turn", user_message_id: 10, client_turn_id: null, resumed: true });
    resumed.push(decided);
    resumed.push({ t: "answer", text: "Understood." });
    await vi.waitFor(() => expect(getSnapshot("7").live.assistant.content).toBe("Understood."));
    expect(getSnapshot("7").status).toBe("streaming");
    resumed.push({ t: "done", user_message_id: 10, assistant_message_id: 11 });
    resumed.end();

    await vi.waitFor(() => expect(getSnapshot("7").live).toBe(null));
    const snapshot = getSnapshot("7");
    expect(snapshot.settled.resume.assistantMessageId).toBe(11);
    expect(snapshot.settled.assistantMessageId).toBe(11);
    expect(snapshot.settled.assistant.trace).toEqual([decided]);
    expect(snapshot.pendingApproval).toBe(null);
    expect(snapshot.deciding).toBe(null);
    expect(ended).toHaveBeenLastCalledWith(expect.objectContaining({ outcome: "answered" }));
  });

  it("pauses again when the resumed answer asks once more", async () => {
    const again = { ...REQUEST, approval_id: "ap-2" };
    await pausedConversation([
      [
        "/approvals/ap-1",
        () =>
          linesResponse([
            { t: "turn", user_message_id: 10, client_turn_id: null, resumed: true },
            {
              t: "approval_decision",
              approval_id: "ap-1",
              decision: "allowed",
              by: "user",
              scope: "once",
              reason: null,
            },
            again,
            { t: "done", user_message_id: 10, assistant_message_id: 11 },
          ]),
      ],
    ]);
    answerApproval("7", { approvalId: "ap-1", answer: "allow_once" });
    await vi.waitFor(() => expect(getSnapshot("7").pendingApproval?.approval_id).toBe("ap-2"));
    expect(getSnapshot("7").status).toBe("approval");
  });

  it("reads the conversation again, saying nothing, when the card was already answered", async () => {
    await pausedConversation([["/approvals/ap-1", () => refusal("approval_not_pending")]]);
    const endedSeq = getSnapshot("7").endedSeq;
    answerApproval("7", { approvalId: "ap-1", answer: "allow_once" });
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(endedSeq + 1));
    const snapshot = getSnapshot("7");
    expect(snapshot.pendingApproval).toBe(null);
    expect(snapshot.approvalFailed).toBe(false);
    expect(snapshot.live).toBe(null);
    expect(logMock.error).not.toHaveBeenCalled();
  });

  it("reads the conversation again, saying nothing, when the stream says the card was answered", async () => {
    await pausedConversation([
      [
        "/approvals/ap-1",
        () =>
          linesResponse([
            {
              t: "error",
              text: "[ERROR_MESSAGE_SYSTEM] This request was already answered; nothing was changed.",
              refused: "approval_not_pending",
            },
            { t: "done", user_message_id: null, assistant_message_id: null },
          ]),
      ],
    ]);
    const endedSeq = getSnapshot("7").endedSeq;
    answerApproval("7", { approvalId: "ap-1", answer: "allow_once" });
    await vi.waitFor(() => expect(getSnapshot("7").endedSeq).toBe(endedSeq + 1));
    const snapshot = getSnapshot("7");
    expect(snapshot.pendingApproval).toBe(null);
    expect(snapshot.live).toBe(null);
    expect(snapshot.approvalFailed).toBe(false);
    expect(logMock.error).not.toHaveBeenCalled();
  });

  it("brings the card back when the answer cannot be sent", async () => {
    await pausedConversation([["/approvals/ap-1", () => refusal("x", 500)]]);
    answerApproval("7", { approvalId: "ap-1", answer: "allow_once" });
    await vi.waitFor(() => expect(getSnapshot("7").approvalFailed).toBe(true));
    const snapshot = getSnapshot("7");
    expect(snapshot.pendingApproval.approval_id).toBe("ap-1");
    expect(snapshot.deciding).toBe(null);
    expect(snapshot.status).toBe("approval");
  });

  it("is stopped like any answer: Stop aborts its stream", async () => {
    const resumed = controlledStream();
    await pausedConversation([
      [
        "/approvals/ap-1",
        (options) => {
          resumed.bind(options.signal);
          return resumed.response;
        },
      ],
    ]);
    answerApproval("7", { approvalId: "ap-1", answer: "allow_once" });
    await vi.waitFor(() => expect(getSnapshot("7").live).not.toBe(null));
    resumed.push({ t: "turn", user_message_id: 10, client_turn_id: null, resumed: true });
    await vi.waitFor(() => expect(getSnapshot("7").live.userMessageId).toBe(10));
    stop("7");
    await vi.waitFor(() => expect(getSnapshot("7").live).toBe(null));
    expect(getSnapshot("7").pendingApproval).toBe(null);
    expect(getSnapshot("7").status).toBe("idle");
  });
});

describe("stopApproval", () => {
  it("refuses the card through the stop route and reads the conversation again", async () => {
    const fetcher = await pausedConversation([
      ["/approvals/ap-1/stop", () => ({ ok: true, json: async () => ({ status: "refused" }) })],
    ]);
    const endedSeq = getSnapshot("7").endedSeq;
    await expect(stopApproval("7")).resolves.toBe(true);
    expect(fetcher.calls.some((c) => c.url.endsWith("/conversations/7/approvals/ap-1/stop"))).toBe(
      true
    );
    expect(getSnapshot("7").pendingApproval).toBe(null);
    expect(getSnapshot("7").endedSeq).toBe(endedSeq + 1);
  });

  it("ends the same way when the card was already answered", async () => {
    await pausedConversation([["/approvals/ap-1/stop", () => refusal("approval_not_pending")]]);
    await expect(stopApproval("7")).resolves.toBe(true);
    expect(getSnapshot("7").pendingApproval).toBe(null);
    expect(logMock.error).not.toHaveBeenCalled();
  });

  it("keeps the card when the stop fails", async () => {
    await pausedConversation([["/approvals/ap-1/stop", () => refusal("x", 500)]]);
    await expect(stopApproval("7")).resolves.toBe(false);
    expect(getSnapshot("7").pendingApproval.approval_id).toBe("ap-1");
    expect(getSnapshot("7").approvalFailed).toBe(true);
  });
});

describe("a Stop that lands as the answer pauses", () => {
  it("refuses the card the answer paused on, as Stop does on a waiting card", async () => {
    const query = controlledStream();
    const fetcher = makeFetcher([
      [
        "/query",
        (options) => {
          query.bind(options.signal);
          return query.response;
        },
      ],
      ["/approvals/ap-1/stop", () => ({ ok: true, json: async () => ({ status: "refused" }) })],
    ]);
    configureTurnStore({ fetcher });
    send("7", { question: "search it" });
    await vi.waitFor(() => expect(getSnapshot("7").live).not.toBe(null));
    query.push(PAUSED[0]);
    query.push(REQUEST);
    await vi.waitFor(() => expect(getSnapshot("7").live.userMessageId).toBe(10));
    stop("7");

    await vi.waitFor(() =>
      expect(fetcher.calls.some((c) => c.url.endsWith("/approvals/ap-1/stop"))).toBe(true)
    );
    await vi.waitFor(() => expect(getSnapshot("7").deciding).toBe(null));
    expect(getSnapshot("7").pendingApproval).toBe(null);
    expect(getSnapshot("7").status).toBe("idle");
  });
});

describe("a Stop that lands as the answer pauses, with a message queued", () => {
  it("holds the queued message until the card is refused, so the refusal says Stop", async () => {
    const query = controlledStream();
    let queries = 0;
    let refuse = null;
    const fetcher = makeFetcher([
      [
        "/query",
        (options) => {
          queries += 1;
          if (queries > 1) return linesResponse([{ t: "answer", text: "next" }, { t: "done" }]);
          query.bind(options.signal);
          return query.response;
        },
      ],
      [
        "/approvals/ap-1/stop",
        () =>
          new Promise((resolve) => {
            refuse = () => resolve({ ok: true, json: async () => ({ status: "refused" }) });
          }),
      ],
    ]);
    configureTurnStore({ fetcher });
    send("7", { question: "search it" });
    await vi.waitFor(() => expect(getSnapshot("7").live).not.toBe(null));
    query.push(PAUSED[0]);
    query.push(REQUEST);
    await vi.waitFor(() => expect(getSnapshot("7").live.userMessageId).toBe(10));
    expect(send("7", { question: "queued meanwhile" })).toBe("queuedHere");
    stop("7");

    await vi.waitFor(() => expect(refuse).not.toBe(null));
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(queries).toBe(1);
    refuse();
    await vi.waitFor(() => expect(queries).toBe(2));
  });
});

describe("what the backend says of the waiting card", () => {
  it("takes the card a read of the conversation found, and drops it when none waits", () => {
    configureTurnStore({ fetcher: makeFetcher([]) });
    setPendingApproval("9", {
      approval_id: "ap-9",
      assistant_message_id: 3,
      mode: "auto",
      calls: [],
    });
    expect(getSnapshot("9").status).toBe("approval");
    setPendingApproval("9", null);
    expect(getSnapshot("9").pendingApproval).toBe(null);
    expect(getStatuses().get("9")).toMatchObject({ status: "idle", approvalKnown: true });
  });

  it("drops a card the history list no longer says waits, unless it changed since the read", async () => {
    const since = approvalReadMark();
    await pausedConversation();
    // A read that started before the pause says nothing of it.
    syncApprovalsFromList([{ id: 7, approval_pending: false }], { since });
    expect(getSnapshot("7").pendingApproval).not.toBe(null);
    syncApprovalsFromList([{ id: 7, approval_pending: false }], { since: approvalReadMark() });
    expect(getSnapshot("7").pendingApproval).toBe(null);
  });
});

describe("a queued message adopted from the backend at open", () => {
  const ROW = {
    queue_id: "0b6f2f5e-2a43-4f7e-9a51-7c3d2b1e9f00",
    conversation_id: 7,
    position: 1,
    question: "left behind",
    image_paths: null,
    attachments: null,
  };
  const withCard = (pending) => [
    ["/queue", () => ({ ok: true, json: async () => [ROW] })],
    [
      "/conversations/7",
      (_options, url) =>
        url.endsWith("/conversations/7")
          ? { ok: true, json: async () => ({ ...detail, pending_approval: pending }) }
          : null,
    ],
  ];
  // makeFetcher matches substrings: "/conversations/7" would answer every
  // route of the conversation, so the detail route answers only its own URL.
  function fetcherWith(routes, onQuery) {
    const calls = [];
    const fetcher = vi.fn(async (url, options = {}) => {
      const u = String(url);
      calls.push(u);
      if (u.includes("/query")) return onQuery();
      for (const [pattern, answer] of routes) {
        if (u.includes(pattern)) {
          const response = answer(options, u);
          if (response) return response;
        }
      }
      return { ok: true, json: async () => [] };
    });
    fetcher.calls = calls;
    return fetcher;
  }

  it("is never sent before the window knows whether a card waits: it holds behind one", async () => {
    let queries = 0;
    const fetcher = fetcherWith(withCard(PENDING_CARD), () => {
      queries += 1;
      return linesResponse([{ t: "done" }]);
    });
    configureTurnStore({ fetcher });

    await reconcileQueue("7");
    await vi.waitFor(() => expect(getSnapshot("7").status).toBe("approval"));
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(queries).toBe(0);
    expect(getSnapshot("7").queue).toHaveLength(1);
    expect(fetcher.calls.some((u) => u.endsWith("/conversations/7"))).toBe(true);
  });

  it("is sent once the conversation is read and no card waits", async () => {
    let queries = 0;
    const fetcher = fetcherWith(withCard(null), () => {
      queries += 1;
      return linesResponse([{ t: "done" }]);
    });
    configureTurnStore({ fetcher });

    await reconcileQueue("7");
    await vi.waitFor(() => expect(queries).toBe(1));
    const read = fetcher.calls.findIndex((u) => u.endsWith("/conversations/7"));
    const query = fetcher.calls.findIndex((u) => u.includes("/query"));
    expect(read).toBeGreaterThanOrEqual(0);
    expect(read).toBeLessThan(query);
  });

  it("does not read the conversation again when the page already said", async () => {
    let queries = 0;
    const fetcher = fetcherWith(withCard(null), () => {
      queries += 1;
      return linesResponse([{ t: "done" }]);
    });
    configureTurnStore({ fetcher });
    setPendingApproval("7", null);

    await reconcileQueue("7");
    await vi.waitFor(() => expect(queries).toBe(1));
    // The first-turn probe reads the conversation before its send: that read
    // alone, never one more for the card.
    const query = fetcher.calls.findIndex((u) => u.includes("/query"));
    expect(
      fetcher.calls.slice(0, query).filter((u) => u.endsWith("/conversations/7"))
    ).toHaveLength(1);
  });
});
