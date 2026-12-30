import { vi } from "vitest";

// A small in-memory conversations backend for the tests that run several
// conversations at once (the Arena): it creates them, keeps their rows, their
// settings and their waiting card, and hands each turn's stream to the test.

const enc = new TextEncoder();
const json = (data, status = 200) => ({
  ok: status < 400,
  status,
  json: async () => data,
  text: async () => JSON.stringify(data),
});

const DEFAULTS = {
  reasoning_effort: "medium",
  temperature: 0.2,
  top_p: 0.9,
  compaction_threshold: 80,
  web_search_enabled: false,
  custom_prompt: "",
};

function controlledStream(signal) {
  const chunks = [];
  let waiting = null;
  let failure = null;
  const wake = () => {
    if (!waiting || (chunks.length === 0 && !failure)) return;
    const { resolve, reject } = waiting;
    waiting = null;
    if (chunks.length > 0) resolve(chunks.shift());
    else reject(failure);
  };
  signal?.addEventListener("abort", () => {
    failure = Object.assign(new Error("Aborted"), { name: "AbortError" });
    wake();
  });
  return {
    response: {
      ok: true,
      status: 200,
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
    push: (event) => {
      chunks.push({ done: false, value: enc.encode(`${JSON.stringify(event)}\n`) });
      wake();
    },
    end: () => {
      chunks.push({ done: true, value: undefined });
      wake();
    },
    fail: (error) => {
      failure = error;
      wake();
    },
  };
}

/**
 * `fetch(url, options)` answers as the backend does; `get`, `post`, `patch` and
 * `put` are the API client's over the same state. `turns` lists each turn in the
 * order it was asked: `{conversationId, body, approvalId, signal, start(),
 * say(text), pause(approval), finish(text), refuse(text), cut()}`.
 */
export function makeConversationBackend({ models = [] } = {}) {
  const conversations = new Map();
  const turns = [];
  const calls = [];
  let nextId = 100;
  let nextRow = 1;
  const state = { models, failCreate: false, refuseTurns: new Set(), compacting: false };

  const conversationOf = (id) => conversations.get(String(id));
  const publicRow = (c) => ({
    id: Number(c.id),
    name: "New Conversation",
    ephemeral: c.ephemeral,
    llm_id: c.llm_id,
    ...c.settings,
    messages: c.rows,
    pending_approval: c.pending,
  });

  function openTurn(conversation, body, options, approvalId = null) {
    const stream = controlledStream(options.signal);
    const row = { question: null, answer: null };
    const turn = {
      conversationId: conversation.id,
      llmId: conversation.llm_id,
      body,
      approvalId,
      signal: options.signal,
      start: () => {
        if (approvalId) {
          row.answer = conversation.rows.at(-1);
          conversation.pending = null;
        } else {
          if (body.edit_of_message_id || body.regenerate) {
            const from = body.edit_of_message_id ?? body.regenerate_user_message_id;
            const old = conversation.rows.find((r) => r.id === from);
            conversation.rows = conversation.rows.filter((r) => r.id < from);
            body.question ??= old.content;
          }
          row.question = {
            id: nextRow++,
            sender: "user",
            content: body.question,
            trace: null,
            client_turn_id: body.client_turn_id,
          };
          conversation.rows = [...conversation.rows, row.question];
        }
        stream.push({
          t: "turn",
          user_message_id: conversation.rows.findLast((r) => r.sender === "user").id,
          client_turn_id: body.client_turn_id ?? null,
        });
      },
      say: (text) => stream.push({ t: "answer", text }),
      event: (event) => stream.push(event),
      store: (content, trace = null) => {
        if (approvalId) {
          conversation.rows = conversation.rows.map((r) =>
            r === row.answer ? { ...r, content, trace: [...r.trace, ...(trace ?? [])] } : r
          );
        } else {
          row.answer = { id: nextRow++, sender: "llm", content, trace };
          conversation.rows = [...conversation.rows, row.answer];
        }
        return conversation.rows.at(-1).id;
      },
      done: (assistantId = null) => {
        stream.push({ t: "done", user_message_id: null, assistant_message_id: assistantId });
        stream.end();
      },
      /** The whole turn: its question written, its answer, its end. */
      finish: (text) => {
        if (!row.question && !row.answer) turn.start();
        turn.say(text);
        turn.done(turn.store(text));
      },
      /** The answer pauses on a permission card. */
      pause: (approval_id, call) => {
        if (!row.question) turn.start();
        const request = { t: "approval_request", approval_id, mode: "ask", calls: [call] };
        const id = turn.store("[Waiting for the user's approval.]", [request]);
        conversation.pending = {
          approval_id,
          assistant_message_id: id,
          mode: "ask",
          calls: [call],
        };
        stream.push(request);
        turn.done(id);
      },
      refuse: (text) => {
        if (!row.question && !row.answer) turn.start();
        stream.push({ t: "error", text });
        turn.done(turn.store(text));
      },
      cut: () => stream.fail(new TypeError("network error")),
    };
    turns.push(turn);
    return stream.response;
  }

  async function fetch(url, options = {}) {
    const path = String(url).replace(/^.*\/erudi/, "");
    const method = options.method ?? "GET";
    const body = options.body ? JSON.parse(options.body) : {};
    calls.push({ method, path, body });
    if (path === "/llms/local") return json(state.models);
    if (path === "/conversations/" && method === "POST") {
      if (state.failCreate) return json({ error: { type: "DATABASE_BUSY" } }, 503);
      const { llm_id, ephemeral, permission_mode = null, ...values } = body;
      const conversation = {
        id: String(nextId++),
        llm_id,
        ephemeral: Boolean(ephemeral),
        settings: { ...DEFAULTS, ...values },
        rows: [],
        pending: null,
        permissions: { mode: permission_mode, rules: [] },
      };
      conversations.set(conversation.id, conversation);
      return json(publicRow(conversation), 201);
    }
    if (path === "/conversations/") return json([]);
    const match = path.match(/^\/conversations\/([\w-]+)(\/.*)?$/);
    if (!match || match[1] === "queue") return json({ deleted: true });
    const conversation = conversationOf(match[1]);
    // As the backend: no row, whether the conversation exists or not.
    if (!conversation && match[2] === "/fetch_messages") return json([]);
    if (!conversation) return json({ error: { type: "CONVERSATION_NOT_FOUND" } }, 404);
    const rest = match[2] ?? "";
    if (rest === "/query") {
      if (state.refuseTurns.has(conversation.id)) return json({ error: {} }, 500);
      return openTurn(conversation, body, options);
    }
    if (rest === "/fetch_messages") return json(conversation.rows);
    if (rest === "/queue") return method === "GET" ? json([]) : json({}, 201);
    if (rest === "/context") {
      return json({ categories: { messages: 100, free: 900 }, window: { working: 1000 } });
    }
    if (rest === "/compact") {
      // The engine summarizes for one conversation at a time.
      if (state.compacting) return json({ error: { type: "ENGINE_BUSY" } }, 409);
      state.compacting = true;
      await new Promise((resolve) => setTimeout(resolve, 0));
      state.compacting = false;
      return json({ summarized: 2 });
    }
    if (rest === "/permissions") {
      const held = conversation.permissions;
      if (method === "PUT" && body.mode) held.mode = body.mode;
      return json({ ...held, effective_mode: held.mode ?? "ask", settled: false });
    }
    const approval = rest.match(/^\/approvals\/([\w-]+)(\/stop)?$/);
    if (approval) {
      if (!approval[2]) return openTurn(conversation, body, options, approval[1]);
      conversation.pending = null;
      return json({});
    }
    const retracted = rest.match(/^\/turns\/([\w-]+)\/retract$/);
    if (retracted) {
      const at = conversation.rows.findIndex((r) => r.client_turn_id === retracted[1]);
      if (at < 0) return json({ removed: false, title_reset: false });
      conversation.rows = conversation.rows.slice(0, at);
      conversation.pending = null;
      return json({ removed: true, title_reset: conversation.rows.length === 0 });
    }
    if (rest === "" && method === "DELETE") {
      conversations.delete(conversation.id);
      return json({});
    }
    if (rest === "" && method === "PATCH") {
      const { llm_id, ...values } = body;
      if (llm_id !== undefined) conversation.llm_id = llm_id;
      conversation.settings = { ...conversation.settings, ...values };
    }
    return json(publicRow(conversation));
  }

  const client = (method) => async (path, body) => {
    const res = await fetch(`/erudi${path}`, {
      method,
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    if (!res.ok) throw Object.assign(new Error(`HTTP ${res.status}`), { status: res.status });
    return res.json();
  };

  return {
    state,
    conversations,
    turns,
    calls,
    fetch: vi.fn(fetch),
    get: client("GET"),
    post: client("POST"),
    patch: client("PATCH"),
    put: client("PUT"),
    /** The turns asked of a conversation. */
    turnsOf: (id) => turns.filter((turn) => turn.conversationId === String(id)),
    /** The backend restarted: it holds no ephemeral conversation any more. */
    restart: () => conversations.clear(),
  };
}
