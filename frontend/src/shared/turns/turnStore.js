// The conversation turn store: a turn belongs to the app, not to the page
// that shows it. A session singleton like shared/compactingConversations.js,
// keyed by conversation id (strings, the route's form), holding the NDJSON
// fetch, the accumulation (text, trace, notices), the title stream, the queue
// and the statuses. Pages subscribe through useSyncExternalStore
// (useConversationTurn / useTurnStatuses) and render the store's tail after
// the rows they fetched; the store needs no page — a turn keeps running, and
// a queued one dispatches, with no subscriber at all.
import { tracedFetch } from "../../services/api/client";
import { API_BASE_URL } from "../../config/api.js";
import { createLogger } from "../../utils/logger";
import { baseName } from "../../utils/messageContent";
import { createTurnAccumulator } from "./ndjsonTurn";
import { readNdjson } from "./readNdjson";
import { isEngineBusy, requestSlot, resetEngineSlot } from "./engineSlot";

export { isEngineBusy } from "./engineSlot";

const log = createLogger("turnStore");

// Streamed answer and thinking text reaches the subscribers at most once per
// this many milliseconds (about 30 renders a second): a burst of tokens costs
// one render of the message being written (#618). A timer rather than an
// animation frame so that a hidden or minimized window, where frames stop,
// keeps receiving.
export const ANSWER_FLUSH_MS = 33;

// The name the backend stores for a conversation with no title: a
// conversation still carrying it is titled with its next turn (so a title
// that never came out, or a first exchange taken back, is titled again).
const DEFAULT_CONVERSATION_NAME = "New Conversation";

// Test seam: the stream tests inject their fetch. Product code never calls it.
let injectedFetcher = null;
// The fetch used for every request: the injected one in tests, tracedFetch
// otherwise — read at call time, so a test that partially mocks the API
// client without streaming never touches it.
const request = (...args) => (injectedFetcher ?? tracedFetch)(...args);
export function configureTurnStore({ fetcher: injected } = {}) {
  injectedFetcher = injected ?? null;
}

// id -> mutable record (internal). Snapshots are immutable per id: a flush
// produces a new object for that id only, so only its subscribers re-render.
const records = new Map();
const snapshots = new Map();
const listeners = new Set();
// The conversation the user is looking at (null between pages): what decides
// a turn ends seen or unseen.
let viewing = null;
// +1 on any turn end, any conversation: the loaded model may have changed.
let engineVersionCounter = 0;
// The sidebar's statuses: one stable Map, rebuilt only when an entry changes.
let statusesCache = new Map();

const EMPTY_SNAPSHOT = Object.freeze({
  status: "idle",
  live: null,
  settled: null,
  queue: Object.freeze([]),
  memoryWarning: null,
  engineFailure: null,
  titleDraft: null,
  endedSeq: 0,
});

const newTurnId = () =>
  globalThis.crypto?.randomUUID?.() ??
  `turn-${Date.now()}-${Math.random().toString(36).slice(2)}`;

const notify = () => {
  listeners.forEach((listener) => listener());
};

function ensureRecord(id) {
  const key = String(id);
  let record = records.get(key);
  if (!record) {
    record = {
      id: key,
      queue: [],
      live: null,
      settled: null,
      memoryWarning: null,
      engineFailure: null,
      titleDraft: null,
      endedSeq: 0,
      unseen: null,
      // Once true, the conversation is known titled and non-empty: the
      // first-turn probe is skipped for the rest of the session.
      probeSettled: false,
      flusher: null,
      dropped: false,
    };
    records.set(key, record);
  }
  return record;
}

const statusOf = (record) => {
  if (record.live) {
    const view = record.live.acc.view();
    if (view.firstEventSeen) {
      return "streaming";
    }
    return view.reloading || view.compacting ? "loading-model" : "waiting";
  }
  if (record.queue.length > 0) {
    return "queued";
  }
  if (record.unseen === "error") {
    return "error-unseen";
  }
  if (record.unseen === "done") {
    return "done-unseen";
  }
  return "idle";
};

const userBubbleOf = (item) => ({
  content: item.question,
  images: item.images,
  imagePaths: item.imagePaths,
  attachmentNames: item.attachmentPaths.map(baseName),
});

function buildSnapshot(record) {
  const live = record.live;
  const view = live ? live.acc.view() : null;
  return {
    status: statusOf(record),
    live: live
      ? {
          turnId: live.turnId,
          phase: live.phase,
          user: userBubbleOf(live.item),
          assistant: {
            content: view.content,
            trace: view.trace,
            streaming: true,
            reloading: view.reloading,
            compacting: view.compacting,
            error: view.sawError,
          },
          firstReply: live.firstReply && !view.firstEventSeen,
          userMessageId: view.userMessageId,
        }
      : null,
    settled: record.settled,
    queue: record.queue.map((item) => ({ turnId: item.turnId, user: userBubbleOf(item) })),
    memoryWarning: record.memoryWarning,
    engineFailure: record.engineFailure,
    titleDraft: record.titleDraft,
    endedSeq: record.endedSeq,
  };
}

const sameStatusEntry = (a, b) =>
  a && b && a.status === b.status && a.queued === b.queued && a.titleDraft === b.titleDraft;

function publish(id) {
  const key = String(id);
  const record = records.get(key);
  if (!record || record.dropped) {
    snapshots.delete(key);
    if (statusesCache.has(key)) {
      statusesCache = new Map(statusesCache);
      statusesCache.delete(key);
    }
    notify();
    return;
  }
  const snapshot = buildSnapshot(record);
  snapshots.set(key, snapshot);
  const entry = {
    status: snapshot.status,
    queued: record.queue.length,
    titleDraft: record.titleDraft,
  };
  if (!sameStatusEntry(statusesCache.get(key), entry)) {
    statusesCache = new Map(statusesCache);
    statusesCache.set(key, entry);
  }
  notify();
}

// ---------------------------------------------------------------------------
// The coalescing window (#618), moved as is from the page: the first token
// paints at once, tokens that arrive inside the window wait for its end, and
// one paint carries them all; every other event paints now.
function makeCoalescer(paint) {
  let window = null;
  let pending = false;
  const paintNow = () => {
    pending = false;
    paint();
  };
  const open = () => {
    window = setTimeout(() => {
      window = null;
      if (pending) {
        paintNow();
        open();
      }
    }, ANSWER_FLUSH_MS);
  };
  return {
    // `immediate` paints inside a window already open and leaves it running,
    // so the tokens that follow still coalesce.
    coalesce(immediate = false) {
      if (window !== null && !immediate) {
        pending = true;
        return;
      }
      paintNow();
      if (window === null) {
        open();
      }
    },
    now: paintNow,
    // The final publication carries everything received: the window in
    // progress has nothing left to say.
    stop() {
      clearTimeout(window);
      window = null;
      pending = false;
    },
  };
}

// ---------------------------------------------------------------------------
// First-turn probe (one round per conversation and session): whether this is
// the conversation's first exchange (no persisted rows — the first-reply hint)
// and whether the title should stream first (still at the default name, not
// ephemeral). Derived here, never passed by the caller: a conversation whose
// first exchange was taken back, or dumped still untitled, is titled again at
// its next send. On a probe failure the turn runs untitled and unhinted —
// degraded, and the /query that follows would say what is wrong.
async function probeConversation(record, signal) {
  if (record.probeSettled) {
    return { first: false, title: false };
  }
  try {
    const [convRes, msgRes] = await Promise.all([
      request(`${API_BASE_URL}/conversations/${record.id}`, { signal }),
      request(`${API_BASE_URL}/conversations/${record.id}/fetch_messages`, { signal }),
    ]);
    const conversation = convRes.ok ? await convRes.json() : null;
    const rows = msgRes.ok ? await msgRes.json() : null;
    const first = Array.isArray(rows) && rows.length === 0;
    const title = Boolean(
      conversation && conversation.name === DEFAULT_CONVERSATION_NAME && !conversation.ephemeral
    );
    if (conversation && !title && !first) {
      record.probeSettled = true;
    }
    return { first, title };
  } catch (error) {
    if (signal?.aborted) {
      throw error;
    }
    log.warn(`Could not read conversation ${record.id} before its turn`, error);
    return { first: false, title: false };
  }
}

// The title runs BEFORE the chat, holding the engine slot with it as ONE job:
// llama.cpp runs one slot with no prompt cache, so a title that ran after the
// first turn would overwrite the conversation's KV and the second message
// would re-read the whole conversation. Both requests already serialize on
// the backend's generation lock, so awaiting adds only the title's own time
// before the chat request starts its attachment and Knowledge Base
// preparation. The sidebar reads the title as it streams (`titleDraft`).
async function streamTitle(record, question, signal) {
  try {
    const res = await request(`${API_BASE_URL}/conversations/${record.id}/generate_title`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
      signal,
    });
    if (!res.ok) {
      return;
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let fullTitle = "";
    let titleDone = false;
    while (!titleDone) {
      const { done, value } = await reader.read();
      titleDone = done;
      if (done) {
        break;
      }
      fullTitle += decoder.decode(value, { stream: true });
      record.titleDraft = fullTitle.trim() || null;
      publish(record.id);
    }
    if (fullTitle.trim()) {
      record.probeSettled = true;
    }
  } catch (error) {
    if (signal?.aborted) {
      // The user left or deleted the conversation: the caller says so once.
      throw error;
    }
    log.error("Title generation failed", error);
  }
}

// ---------------------------------------------------------------------------

async function runTurn(record, item) {
  const id = record.id;
  const live = record.live;
  const { controller, acc } = live;
  const leftByUser = () => controller.signal.aborted;
  const paint = makeCoalescer(() => publish(id));

  try {
    // A change made just before sending (a slider still within its save
    // delay, a save on its way) is saved first, so this turn runs on it. The
    // conversation's stored values are then what the backend reads: the
    // payload no longer carries them.
    if (record.flusher) {
      await record.flusher();
    }

    const probe = await probeConversation(record, controller.signal);
    live.firstReply = probe.first;
    publish(id);
    if (probe.title) {
      await streamTitle(record, item.question, controller.signal);
    }

    live.phase = "query";
    publish(id);
    const res = await request(`${API_BASE_URL}/conversations/${id}/query`, {
      method: "POST",
      signal: controller.signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: item.question,
        images: item.images,
        image_paths: item.imagePaths,
        attachments: item.attachmentPaths,
        // The turn's id on this side (backend contract): the `turn` event
        // echoes it with the persisted user row's id.
        client_turn_id: item.turnId,
      }),
    });

    if (res.ok) {
      let parseWarned = false;
      try {
        await readNdjson(res.body, (rawLine) => {
          const line = rawLine.trim();
          if (!line) {
            return undefined;
          }
          let evt;
          try {
            evt = JSON.parse(line);
          } catch (parseError) {
            // The line is skipped and the stream goes on: degraded, once per
            // turn so a garbled stream cannot flood the log.
            if (!parseWarned) {
              parseWarned = true;
              log.warn(`Skipping an unparseable stream line (${line.length} chars)`, parseError);
            }
            return undefined;
          }
          const { flush, immediate } = acc.apply(evt);
          const view = acc.view();
          if (evt.t === "memory_warning") {
            record.memoryWarning = view.memoryWarning;
          }
          if (view.engineFailure && record.engineFailure !== view.engineFailure) {
            record.engineFailure = view.engineFailure;
          }
          if (flush === "coalesce") {
            paint.coalesce(immediate);
          } else {
            paint.now();
          }
          return view.sawDone;
        });
      } catch (streamError) {
        if (leftByUser()) {
          log.info(`Answer of conversation ${id} abandoned: the user left or deleted it`);
        } else {
          log.error("Streaming error during response generation", streamError);
          acc.connectionLost();
          paint.now();
        }
      }
    } else {
      log.error("Server error during response generation", { status: res.status });
      try {
        await request(`${API_BASE_URL}/conversations/${id}/store_error_message`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
        });
      } catch (storeError) {
        log.error("Failed to store error message", storeError);
      }
      acc.httpFailure();
      paint.now();
    }
  } catch (error) {
    if (leftByUser()) {
      log.info(`Message to conversation ${id} abandoned: the user left or deleted it`);
    } else {
      // The send itself failed (the title or the POST never answered): the
      // same red line as a dropped stream, so the turn never ends silently.
      log.error("Failed to send message", error);
      acc.connectionLost();
      paint.now();
    }
  } finally {
    paint.stop();
  }
}

function finalizeTurn(record, item, aborted) {
  if (!record.live || record.live.item !== item) {
    return;
  }
  const acc = record.live.acc;
  const final = acc.finalView();
  const turnId = record.live.turnId;
  record.live = null;
  engineVersionCounter += 1;
  if (record.dropped) {
    // The conversation is gone (deleted, or an ephemeral one left): nothing
    // to keep, nobody to tell beyond the engine version.
    notify();
    return;
  }
  record.settled = {
    turnId,
    user: userBubbleOf(item),
    assistant: {
      content: final.content,
      trace: final.trace,
      streaming: false,
      error: final.sawError,
    },
    userMessageId: final.userMessageId,
    assistantMessageId: final.assistantMessageId,
  };
  // A completed turn that carried no memory warning clears the amber block:
  // the margin recovered (compaction sufficed, or the model changed), so a
  // stale warning must not linger.
  if (!final.sawMemoryWarning) {
    record.memoryWarning = null;
  }
  record.endedSeq += 1;
  // The turn ended out of sight (another conversation, another page, a
  // hidden window): the sidebar says so until the conversation is viewed. A
  // turn the user aborted is not an unseen answer.
  const seen =
    viewing === record.id && !(typeof document !== "undefined" && document.hidden);
  record.unseen = seen || aborted ? null : final.sawError ? "error" : "done";
  publish(record.id);
}

async function dispatch(record, item) {
  const release = await requestSlot("chat", record.id);
  if (item.cancelled || record.dropped) {
    release();
    return;
  }
  record.queue = record.queue.filter((queued) => queued !== item);
  record.live = {
    item,
    turnId: item.turnId,
    phase: "title",
    controller: new AbortController(),
    acc: createTurnAccumulator({ conversationId: record.id }),
    firstReply: false,
  };
  publish(record.id);
  try {
    await runTurn(record, item);
  } finally {
    finalizeTurn(record, item, record.live?.controller.signal.aborted ?? true);
    release();
  }
}

// ---------------------------------------------------------------------------
// API

/**
 * Sends a turn. Starts at once when nothing holds the engine; otherwise waits
 * its turn — behind this conversation's own turn (`queuedHere`) or another
 * conversation's or the Arena's (`queuedBehind`) — and dispatches by itself,
 * page mounted or not.
 */
export function send(id, { question, images = [], imagePaths = [], attachments = [] } = {}) {
  const record = ensureRecord(id);
  record.dropped = false;
  const item = {
    turnId: newTurnId(),
    question,
    images,
    imagePaths,
    attachmentPaths: attachments,
    cancelled: false,
  };
  const queuedHere = Boolean(record.live) || record.queue.length > 0;
  const busyElsewhere = isEngineBusy();
  record.queue.push(item);
  publish(record.id);
  dispatch(record, item);
  const placement = queuedHere ? "queuedHere" : busyElsewhere ? "queuedBehind" : "started";
  return { placement, turnId: item.turnId };
}

/** Reserved for F2 (the composer's square button): aborts the live turn. */
export function stop(id) {
  const record = records.get(String(id));
  record?.live?.controller.abort();
}

/**
 * The conversation is gone (deleted from the history row, or an ephemeral one
 * left, #428): its answer is aborted — the user asked for it, so the abort is
 * neither an error nor a red bubble — and its queue is dropped.
 */
export function dropConversation(id) {
  const record = records.get(String(id));
  if (!record) {
    return;
  }
  record.dropped = true;
  record.queue.forEach((item) => {
    item.cancelled = true;
  });
  record.queue = [];
  record.live?.controller.abort();
  records.delete(record.id);
  publish(record.id);
}

/**
 * The page shows conversation `id` now (null when no conversation page is
 * mounted): what decides a turn ends seen, and what clears the unseen state.
 */
export function setViewing(id) {
  viewing = id === null || id === undefined ? null : String(id);
  const record = viewing ? records.get(viewing) : null;
  if (record && record.unseen) {
    record.unseen = null;
    publish(record.id);
  }
}

/** The page's refetch covered the settled turn (#303): the tail drops it. */
export function acknowledgeSettled(id) {
  const record = records.get(String(id));
  if (record?.settled) {
    record.settled = null;
    publish(record.id);
  }
}

/**
 * Clears the amber memory warning — when the page leaves the conversation,
 * when its model changes, or when the contention ended (`reason` then names
 * what may be cleared, so a warning of another reason that replaced it
 * meanwhile stays).
 */
export function clearMemoryWarning(id, { reason } = {}) {
  const record = records.get(String(id));
  if (!record || !record.memoryWarning) {
    return;
  }
  if (reason && record.memoryWarning.reason !== reason) {
    return;
  }
  record.memoryWarning = null;
  publish(record.id);
}

/** The engine-failure dialog was dismissed. */
export function clearEngineFailure(id) {
  const record = records.get(String(id));
  if (record?.engineFailure) {
    record.engineFailure = null;
    publish(record.id);
  }
}

/**
 * The page registers its settings flush (useConversationSettings.flush): a
 * turn dispatched for this conversation awaits it first, so a change still
 * within its save delay is on the turn. Returns the unregister function.
 */
export function registerFlusher(id, flush) {
  const record = ensureRecord(id);
  record.flusher = flush;
  return () => {
    if (record.flusher === flush) {
      record.flusher = null;
    }
  };
}

export function subscribe(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** The immutable snapshot of one conversation (stable between changes). */
export function getSnapshot(id) {
  return snapshots.get(String(id)) ?? EMPTY_SNAPSHOT;
}

/**
 * The sidebar's statuses: a stable `Map<id, {status, queued, titleDraft}>`,
 * a new Map only when an entry changed (never on a token flush).
 */
export function getStatuses() {
  return statusesCache;
}

/** +1 on any turn end, any conversation: the loaded model may have changed. */
export function engineVersion() {
  return engineVersionCounter;
}

/** Test helper: abort everything and forget every conversation. */
export function resetTurnStore() {
  for (const record of records.values()) {
    record.dropped = true;
    record.queue.forEach((item) => {
      item.cancelled = true;
    });
    record.queue = [];
    record.live?.controller.abort();
  }
  records.clear();
  snapshots.clear();
  statusesCache = new Map();
  viewing = null;
  engineVersionCounter = 0;
  injectedFetcher = null;
  resetEngineSlot();
  notify();
}
