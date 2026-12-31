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
import {
  baseName,
  decodeMarkerPath,
  ERROR_SENTINEL,
  getDisplayContent,
  getImagePaths,
} from "../../utils/messageContent";
import { withoutPastedImageFiles } from "../../utils/pastedImagePaths";
import { errorTurnTrace, openApprovalRequest } from "../../utils/traceEvents";
import { APPROVAL_NOT_PENDING } from "../../utils/permissions";
import i18n from "../../i18n";
import { composerContentOf, queueRestore } from "../composerDrafts";
import { readMessageRecord } from "../../utils/messageRecord";
import { createTurnAccumulator, joinFailure, TURN_ID_REUSED } from "./ndjsonTurn";
import { readChunk, readNdjson } from "./readNdjson";
import { noteConversation } from "./cloudConversations";
import { getSlotHolder, requestSlot, resetEngineSlot } from "./engineSlot";
import { whenQueueSettled } from "./queueSettle";
import { DEFAULT_CONVERSATION_NAME } from "../../utils/conversationNames";

export { isEngineBusy } from "./engineSlot";

const log = createLogger("turnStore");

// Streamed answer and thinking text reaches the subscribers at most once per
// this many milliseconds (about 30 renders a second): a burst of tokens costs
// one render of the message being written (#618). A timer rather than an
// animation frame so that a hidden or minimized window, where frames stop,
// keeps receiving.
export const ANSWER_FLUSH_MS = 33;

// A query whose `queue_id` names no message queued in its conversation (it
// was sent already, or put back by the settle) is refused before anything is
// written (`QUEUE_ITEM_GONE` in backend/src/domains/conversations/services.py):
// a 409 whose detail says it, or this `refused` reason on the stream.
export const QUEUE_ITEM_GONE = "queue_item_gone";

// Test seam: the stream tests inject their fetch. Product code never calls it.
let injectedFetcher = null;
// The fetch used for every request: the injected one in tests, tracedFetch
// otherwise — read at call time, so a test that partially mocks the API
// client without streaming never touches it.
const request = (...args) => (injectedFetcher ?? tracedFetch)(...args);
export function configureTurnStore({ fetcher: injected, deleteTimeoutMs, replayGiveUpMs } = {}) {
  injectedFetcher = injected ?? null;
  deleteTimeout = deleteTimeoutMs ?? DELETE_TIMEOUT_MS;
  replayGiveUp = replayGiveUpMs ?? REPLAY_GIVE_UP_MS;
}

// id -> mutable record (internal). Snapshots are immutable per id: a flush
// produces a new object for that id only, so only its subscribers re-render.
const records = new Map();
const snapshots = new Map();
const listeners = new Set();
// Who hears that an answer ended (the system notifications, shared/attention),
// each listener with the scope it hears ("chat" or "arena").
const endListeners = new Map();
// The conversation the user is looking at (null between pages): what decides
// a turn ends seen or unseen.
let viewing = null;
// +1 on any turn end, any conversation: the loaded model may have changed.
let engineVersionCounter = 0;
// The sidebar's statuses: one stable Map, rebuilt only when an entry changes.
let statusesCache = new Map();
// Numbers the queue notices, so a page tells a new one from the one it showed.
let queueNoticeSeq = 0;
// Raised while the backend restarts under a window that stays open (the
// inference-engine switch): nothing is sent until the new backend is ready,
// and the answer the restart cuts is no failure that stops a queue.
let backendGate = null;
// The answers a backend restart cut after their question was written, by
// conversation id (`{ turnId, error }`), until the new backend is ready and
// says whether it saved them (`verifyRestartCut`).
const restartCuts = new Map();
// Counts the changes of the conversations' waiting cards: a read of the
// backend that started before a change says nothing about it
// (`approvalReadMark`).
let approvalChanges = 0;

const EMPTY_SNAPSHOT = Object.freeze({
  status: "idle",
  live: null,
  settled: null,
  queue: Object.freeze([]),
  memoryWarning: null,
  engineFailure: null,
  titleDraft: null,
  regenerateNotice: null,
  editNotice: null,
  retracting: null,
  takingBack: null,
  hidden: null,
  endedSeq: 0,
  queueNotice: null,
  pendingApproval: null,
  deciding: null,
  approvalFailed: false,
});

// A v4 UUID for `client_turn_id` (the backend validates the format): through
// randomUUID when the runtime has it, hand-rolled from getRandomValues
// otherwise.
export const newTurnId = () => {
  if (globalThis.crypto?.randomUUID) {
    return globalThis.crypto.randomUUID();
  }
  const bytes = new Uint8Array(16);
  globalThis.crypto.getRandomValues(bytes);
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
};

const notify = () => {
  listeners.forEach((listener) => listener());
};

function ensureRecord(id) {
  const key = String(id);
  let record = records.get(key);
  if (!record) {
    record = {
      id: key,
      // Whose conversation it is: "chat", or "arena" for a side of the Arena
      // (`claimForArena`), and the composer its messages come back into.
      scope: "chat",
      composerKey: key,
      queue: [],
      live: null,
      settled: null,
      memoryWarning: null,
      engineFailure: null,
      titleDraft: null,
      // Why the last regenerate wrote nothing (a REGENERATE_REFUSALS reason
      // or REGENERATE_FAILED), until the page has said it.
      regenerateNotice: null,
      // Why the last edit wrote nothing (an EDIT_REFUSALS reason, "failed" or
      // "unsure"), until the page has said it.
      editNotice: null,
      // The old rows a regenerate replaced, out of the thread from the moment
      // it starts until a refetch holds the rewritten question (`coverRegenerate`):
      // per conversation, so a queued turn that settles after it cannot
      // bring them back early. `newUserId` is the rewritten question's row.
      hidden: null,
      endedSeq: 0,
      unseen: null,
      // Once true, the conversation is known non-empty: the first-turn probe
      // is skipped for the rest of the session.
      probeSettled: false,
      flusher: null,
      dropped: false,
      // While a DELETE is in flight (beginConversationDelete), queued items
      // wait on this gate instead of posting.
      deleteGate: null,
      // While a take-back's request is in flight (`retract`): what the thread
      // keeps showing, dimmed, and the gate the conversation's next dispatch
      // waits on, so the backend has removed the exchange before the next
      // message is read against it.
      retracting: null,
      retractGate: null,
      // While the take-back of a finished exchange is in flight
      // (`takeBackLast`): `{fromRowId}`, the rows the thread dims meanwhile.
      // It holds `retractGate` too.
      takingBack: null,
      // The highest persisted row id the backend has named for this
      // conversation (`turn` / `done` ids), raising queued turns' baselines.
      maxKnownRowId: null,
      // The latest word about this conversation's queue, for the notice
      // near its composer: `{ kind, at, seq }`, kind "queuedHere",
      // "queuedBehind", "queuedBehindArena" or "gone".
      queueNotice: null,
      // The latest mirror write of this conversation: the next one waits.
      mirrorTail: null,
      // The messages taken out of the queue whose row was asked to go, by
      // their row's name: a `user_injected` naming one finds its record.
      withdrawn: new Map(),
      // The hand-backs of this conversation in flight, chained in order.
      handBacks: null,
      // The card this conversation's answer paused on (backend contract:
      // `{approval_id, assistant_message_id, mode, calls}`), until it is
      // answered, stopped, or refused by the backend. `approvalKnown` once
      // this session knows the conversation's state (a paused turn, a read of
      // the conversation): the sidebar trusts the store over the history
      // list from then on.
      pendingApproval: null,
      approvalKnown: false,
      // While a card waits, and until the answer it resumes ends, this
      // conversation's queued messages hold here (no slot is taken).
      approvalHold: null,
      // The Arena prompt whose answer paused on the card (its `ticket`).
      pausedTicket: null,
      // The card whose answer is on its way (its id), the resume item that
      // carries it, and whether the last answer could not be sent.
      deciding: null,
      resumeItem: null,
      approvalFailed: false,
      approvalMark: 0,
      // The read of the conversation a queued message adopted from the
      // backend waits on (`ensureApprovalKnown`), while it runs.
      approvalRead: null,
    };
    records.set(key, record);
  }
  return record;
}

// `view` is the live accumulator's state, computed once per publish and
// shared with buildSnapshot (never per stream line).
const statusOf = (record, view) => {
  if (view) {
    if (view.firstEventSeen) {
      return "streaming";
    }
    return view.reloading || view.compacting ? "loading-model" : "waiting";
  }
  // An answer paused on a card: nothing runs until the user answers it.
  if (record.pendingApproval) {
    return "approval";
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
  // A regenerate shows the question's stored row: its names are already the
  // ones the thread shows.
  attachmentNames: item.attachmentNames ?? item.attachmentPaths.map(baseName),
});

// The refusals of a regenerate and of an edit (backend contract, the
// `refused` of the stream's error event or the `detail.reason` of a 409):
// each has its own notice in the interface language. "failed" is this side's:
// the request never reached the backend's checks or came back broken, and
// nothing was rewritten. A refusal is the user's gesture answered, never a
// defect: an INFO record (docs/logging.md).
export const REGENERATE_REFUSALS = [
  "nothing_to_regenerate",
  "summarized_zone",
  "turn_in_progress",
  "history_unclear",
];
export const EDIT_REFUSALS = [
  "nothing_to_edit",
  "summarized_zone",
  "turn_in_progress",
  "history_unclear",
];
// The refusals of a take-back (`POST .../turns/{id}/retract`, a 409).
export const TAKE_BACK_REFUSALS = ["not_last_turn", "summarized_zone"];

// An edit or a regenerate: a turn that rewrites the conversation from one of
// its messages (the message and everything after it leave), named by that
// message's row.
const isRewrite = (item) => Boolean(item.regenerate || item.edit);
const rewriteOf = (item) => item.regenerate?.userMessageId ?? item.edit?.userMessageId ?? null;
const refusalsOf = (item) => (item.edit ? EDIT_REFUSALS : REGENERATE_REFUSALS);
// How the log names a rewrite.
const rewriteKind = (item) => (item.edit ? "Edit" : "Regenerate");
export const REGENERATE_FAILED = "failed";
// The connection dropped after the backend answered and before it named the
// turn: it may or may not have rewritten the thread, so the notice says so.
export const REGENERATE_UNSURE = "unsure";

// The old rows an edit or a regenerate replaces, hidden from the thread while
// it runs and until a refetch covers it: the targeted message and everything
// after it, up to the newest row the page knew when it was asked.
const hiddenRowsOf = (item) =>
  isRewrite(item) ? { fromRowId: rewriteOf(item), toRowId: item.baselineRowId ?? Infinity } : null;

function buildSnapshot(record) {
  const live = record.live;
  // One read of the accumulator per publish: the trace is copied here and
  // nowhere else on the hot path.
  const view = live ? live.acc.view() : null;
  return {
    status: statusOf(record, view),
    live: live
      ? {
          turnId: live.turnId,
          baselineRowId: live.item.baselineRowId,
          user: userBubbleOf(live.item),
          assistant: {
            content: view.content,
            trace: view.trace,
            streaming: true,
            reloading: view.reloading,
            compacting: view.compacting,
          },
          firstReply: live.firstReply && !view.firstEventSeen,
          userMessageId: view.userMessageId,
          regenerate: Boolean(live.item.regenerate),
          // An edit, a regenerate or a card's answer: Stop is its way out,
          // never a take-back.
          rewrite: isRewrite(live.item) || Boolean(live.item.resume),
          // A card's answer resuming a paused answer: the row it continues.
          resume: resumeView(live.item),
          // The queued messages that slipped into this answer (`user_injected`),
          // shown between its question and its answer.
          injected: live.injected.map(injectedView),
        }
      : null,
    settled: record.settled,
    queue: record.queue.map((item) => ({
      turnId: item.turnId,
      // The name of its mirror row (`POST .../queue`), shown on its bubble.
      queueId: item.queueId,
      user: userBubbleOf(item),
      regenerate: Boolean(item.regenerate),
      edit: Boolean(item.edit),
      // The row an edit or a regenerate waiting its turn rewrites from.
      rewriteOf: rewriteOf(item),
    })),
    memoryWarning: record.memoryWarning,
    engineFailure: record.engineFailure,
    titleDraft: record.titleDraft,
    regenerateNotice: record.regenerateNotice,
    editNotice: record.editNotice,
    retracting: record.retracting,
    takingBack: record.takingBack,
    hidden: record.hidden,
    endedSeq: record.endedSeq,
    queueNotice: record.queueNotice,
    pendingApproval: record.pendingApproval,
    deciding: record.deciding,
    approvalFailed: record.approvalFailed,
  };
}

// What the page needs of a card's answer to show it in place of the paused
// answer: the card, the row it continues and that row's trace before it.
function resumeView(item) {
  if (!item.resume) {
    return null;
  }
  const { approvalId, assistantMessageId, priorTrace } = item.resume;
  return { approvalId, assistantMessageId, priorTrace };
}

// The gate this conversation's queued messages wait on while a card waits.
function closeApprovalHold(record) {
  if (!record.approvalHold) {
    let open;
    const promise = new Promise((resolve) => {
      open = resolve;
    });
    record.approvalHold = { promise, open };
  }
}

// A change of this conversation's waiting card, newer than any read in flight.
function touchApproval(record) {
  approvalChanges += 1;
  record.approvalMark = approvalChanges;
}

function openApprovalHold(record) {
  if (record.approvalHold) {
    record.approvalHold.open();
    record.approvalHold = null;
  }
}

const sayQueue = (record, kind) => {
  queueNoticeSeq += 1;
  record.queueNotice = { kind, at: Date.now(), seq: queueNoticeSeq };
};

// ---------------------------------------------------------------------------
// The queue's mirror (docs/guides/conversations.md, "Queued messages"): each
// queued message is written to the backend before it can be sent, so a
// reload, a closed window or a quit finds it again (the backend's settle puts
// it back in its conversation, or drops it for an ephemeral one), and the
// backend can take it into the answer being written at a tool step. The
// renderer keeps the order; the mirror only survives it. A message that
// leaves the queue without being sent has its row deleted; one that is sent
// names its row on /query (`queue_id`), and the backend deletes it in the
// transaction that writes the question. A message whose turn ends before its
// question is written has its row deleted too (`finalizeTurn`).
//
// The writes of one conversation go one after the other (`mirrorTail`), so
// the rows' positions follow the order the messages were sent in. A write
// waits for the settle of the previous page (which would put the row back at
// once) and for a backend restart to end.

// Every queue_id this window named (each message it queued) or adopted
// (`reconcileQueue`), whatever became of it since: a row of the backend's
// queue it names is never adopted again.
const knownQueueIds = new Set();
// The conversations deleted or left (`dropConversation`) this session:
// `reconcileQueue` never reads their queue nor makes their record again.
const droppedConversations = new Set();

// The rows whose DELETE failed (or was due while the backend restarted):
// asked again when the backend is back, before any message is sent, and on a
// timer while a message waits on one (`scheduleReplay`). Each maps to
// `{onLateAnswer, since}`: what hears the backend's late answer (null when
// nobody waits for it: a message the user took out of the queue comes back
// into the composer once it is decided) and when it was first left
// unanswered.
const pendingDeletes = new Map();
let retryingDeletes = null;
// A replay was asked while one was running: it runs one more pass.
let replayAgain = false;
// The timer that asks again while a message waits on a DELETE, backing off.
const REPLAY_DELAYS_MS = [250, 500, 1000, 2000, 5000];
let replayTimer = null;
let replayAttempt = 0;
// A DELETE that has not answered after this long is abandoned: it counts as
// no answer (its row is asked for again).
const DELETE_TIMEOUT_MS = 10000;
let deleteTimeout = DELETE_TIMEOUT_MS;
// A message waits on its DELETE this long at most: then it comes back into
// the composer all the same (a duplicate the user can see beats a lost
// message), and its row is no longer asked for by the timer.
const REPLAY_GIVE_UP_MS = 60000;
let replayGiveUp = REPLAY_GIVE_UP_MS;
// +1 at every reset of the store: a replay or a timer of an earlier store
// touches nothing of the new one.
let storeGeneration = 0;

const somebodyWaits = () => [...pendingDeletes.values()].some((entry) => entry.onLateAnswer);

// What a DELETE of a mirror row answers (`{"deleted": bool}`): "deleted"
// (the message was still queued, its row is gone now), "gone" (the backend
// no longer held it: it was sent, slipped into the answer being written, or
// put back by a settle), or "pending" (no answer: an error, a status that is
// not a success, whatever it is, or no answer within `deleteTimeout`; asked
// again later). A body that does not say `false` counts as deleted, so a
// message is never lost.
async function deleteMirrorRow(queueId, onLateAnswer = null) {
  const generation = storeGeneration;
  const keepPending = () => {
    if (generation !== storeGeneration) {
      return "pending";
    }
    const known = pendingDeletes.get(queueId);
    pendingDeletes.set(queueId, {
      onLateAnswer: onLateAnswer ?? known?.onLateAnswer ?? null,
      since: known?.since ?? Date.now(),
    });
    scheduleReplay();
    return "pending";
  };
  if (backendGate) {
    return keepPending();
  }
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), deleteTimeout);
  try {
    const res = await request(`${API_BASE_URL}/conversations/queue/${queueId}`, {
      method: "DELETE",
      signal: controller.signal,
    });
    if (res.ok) {
      const body = typeof res.json === "function" ? await res.json().catch(() => null) : null;
      if (generation === storeGeneration) {
        pendingDeletes.delete(queueId);
      }
      return body?.deleted === false ? "gone" : "deleted";
    }
    if (!pendingDeletes.has(queueId)) {
      log.warn(`Queued message ${queueId} could not be removed yet (HTTP ${res.status})`);
    }
  } catch (error) {
    if (!pendingDeletes.has(queueId)) {
      log.warn(`Queued message ${queueId} could not be removed yet`, error);
    }
  } finally {
    clearTimeout(timer);
  }
  // Asked again later; should the app quit first, the next start puts the
  // message back in its conversation as a sent message without an answer.
  return keepPending();
}

// A message that waited on its DELETE longer than `replayGiveUp` comes back
// (its late answer is "given_up"), with one WARNING; its row is no longer
// asked for.
function giveUpOldDeletes() {
  const now = Date.now();
  for (const [queueId, entry] of [...pendingDeletes]) {
    if (entry.onLateAnswer && now - entry.since >= replayGiveUp) {
      pendingDeletes.delete(queueId);
      log.warn(
        `Queued message ${queueId} could not be removed for ${Math.round(replayGiveUp / 1000)} s: given back all the same`
      );
      entry.onLateAnswer("given_up");
    }
  }
}

/**
 * Asks again for the mirror rows whose DELETE failed; resolves once done. A
 * call while a replay runs is not lost: that replay runs one more pass.
 */
function retryPendingDeletes() {
  giveUpOldDeletes();
  if (pendingDeletes.size === 0 || backendGate) {
    return Promise.resolve();
  }
  if (retryingDeletes) {
    replayAgain = true;
    return retryingDeletes;
  }
  const generation = storeGeneration;
  const run = (async () => {
    do {
      replayAgain = false;
      for (const [queueId, entry] of [...pendingDeletes]) {
        if (backendGate || generation !== storeGeneration || !pendingDeletes.has(queueId)) {
          continue;
        }
        const outcome = await deleteMirrorRow(queueId);
        if (outcome !== "pending" && generation === storeGeneration) {
          entry.onLateAnswer?.(outcome);
        }
      }
      if (generation === storeGeneration) {
        giveUpOldDeletes();
      }
    } while (generation === storeGeneration && replayAgain && pendingDeletes.size > 0);
  })().finally(() => {
    if (retryingDeletes === run) {
      retryingDeletes = null;
    }
  });
  retryingDeletes = run;
  return run;
}

// Before a message is sent, the rows a failed DELETE left behind are asked
// for again, for at most `deleteTimeout`: a DELETE that hangs never holds a
// message (the replay goes on behind it).
function retryPendingDeletesBriefly() {
  let timer;
  return Promise.race([
    retryPendingDeletes(),
    new Promise((resolve) => {
      timer = setTimeout(resolve, deleteTimeout);
    }),
  ]).finally(() => clearTimeout(timer));
}

// While a message waits on a DELETE that got no answer, it is asked again on
// a timer (250 ms, then backing off to 5 s), whatever else happens: no
// message needs to be sent, nor the backend to restart, for it to be decided.
// The timer stops once nobody waits.
function scheduleReplay() {
  if (replayTimer !== null) {
    return;
  }
  if (!somebodyWaits()) {
    replayAttempt = 0;
    return;
  }
  const delay = REPLAY_DELAYS_MS[Math.min(replayAttempt, REPLAY_DELAYS_MS.length - 1)];
  replayAttempt += 1;
  const generation = storeGeneration;
  const timer = setTimeout(async () => {
    try {
      giveUpOldDeletes();
      await retryPendingDeletes();
    } catch (error) {
      log.error("Asking again for the queued messages' removal failed", error);
    } finally {
      if (generation === storeGeneration && replayTimer === timer) {
        replayTimer = null;
        scheduleReplay();
      }
    }
  }, delay);
  replayTimer = timer;
}

function mirrorQueuedItem(record, item) {
  const imagePaths = item.imagePaths.filter(Boolean);
  const previous = record.mirrorTail;
  item.mirror = (async () => {
    if (previous) {
      await previous;
    }
    const settling = whenQueueSettled();
    if (settling) {
      await settling;
    }
    while (backendGate) {
      await backendGate.promise;
    }
    if (item.cancelled) {
      // Left the queue before its row was written: nothing to keep.
      return;
    }
    try {
      const res = await request(`${API_BASE_URL}/conversations/${record.id}/queue`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          queue_id: item.queueId,
          question: item.question,
          image_paths: imagePaths.length > 0 ? imagePaths : undefined,
          attachments: item.attachmentPaths.length > 0 ? item.attachmentPaths : undefined,
        }),
      });
      if (res.ok) {
        item.persisted = true;
        return;
      }
      log.warn(
        `Queued message of conversation ${record.id} not kept for a restart (HTTP ${res.status})`
      );
    } catch (error) {
      log.warn(`Queued message of conversation ${record.id} not kept for a restart`, error);
    }
  })();
  record.mirrorTail = item.mirror;
}

// The message left the queue without being sent (or its turn ended before
// its question was written): its row goes, once its creation has answered.
function forgetMirror(item) {
  if (!item.mirror) {
    return;
  }
  item.mirror.then(() => {
    if (!item.persisted) {
      return undefined;
    }
    item.persisted = false;
    return deleteMirrorRow(item.queueId);
  });
}

// What the composer gets back for a queued message.
const composerItemOf = (item) => ({
  question: item.question,
  images: item.images,
  imagePaths: item.imagePaths,
  attachments: item.attachmentPaths,
});

// The message leaves the queue unsent: it posts nothing, and its mirror goes.
const withdraw = (item) => {
  item.cancelled = true;
  forgetMirror(item);
  return composerItemOf(item);
};

// The message left the queue for the composer: whether it comes back is the
// backend's to say. Resolves (or is, when known at once) "back", "slipped"
// or "slippedBack". One never written to the backend's queue comes back
// ("back"). A mirrored one comes back when its DELETE answers that the row
// was deleted; when the backend no longer held it, it is in the conversation
// (it slipped into the answer being written, or was sent): nothing comes back
// and the page reads the rows again ("slipped"), except during a take-back
// (`slippedComesBack`), whose retract removes it with the answer, its pasted
// images included ("slippedBack"). Without an answer, the replay decides: a
// late `false` may be the replay of a DELETE that committed and whose answer
// was lost, so a late answer gives the message back (a duplicate the user can
// see, never a loss), as does a wait given up (`giveUpOldDeletes`), unless
// the answer's stream said it slipped in (`user_injected`): it is shown
// there already. The item stays known by its row's name
// (`record.withdrawn`), so a `user_injected` naming it finds its record.
function decideOne(record, item, { slippedComesBack = false } = {}) {
  item.cancelled = true;
  if (!item.mirror) {
    return "back";
  }
  record.withdrawn.set(item.queueId, item);
  return item.mirror.then(async () => {
    if (!item.persisted) {
      return "back";
    }
    item.persisted = false;
    let lateAnswer;
    const late = new Promise((resolve) => {
      lateAnswer = resolve;
    });
    const outcome = await deleteMirrorRow(item.queueId, (answer) => {
      if (item.injected) {
        lateAnswer("slipped");
        return;
      }
      if (answer === "gone") {
        log.info(
          `Queued message ${item.queueId} of conversation ${record.id} was no longer queued when asked again: given back all the same`
        );
      }
      lateAnswer(answer === "gone" && slippedComesBack ? "slippedBack" : "back");
    });
    if (outcome === "deleted") {
      return "back";
    }
    if (outcome === "gone") {
      if (slippedComesBack && !item.injected) {
        log.info(
          `Queued message ${item.queueId} of conversation ${record.id} slipped into the answer taken back: given back with it`
        );
        return "slippedBack";
      }
      sentMeanwhile(record, item);
      return "slipped";
    }
    return late;
  });
}

// The message is being answered: a prompt of the Arena has then started on one
// side at least.
const markStarted = (item) => {
  if (item.ticket) {
    item.ticket.started = true;
  }
};

// Whether a decision gives the message back.
const comesBack = (outcome) => outcome === "back" || outcome === "slippedBack";

// Whether `record` is still the store's: a conversation dropped or a store
// reset meanwhile gets nothing back.
const alive = (record) => !record.dropped && records.get(record.id) === record;

// A message taken out of the queue was no longer queued in the backend: it is
// in the conversation now. Nothing is said; the page reads the rows again.
function sentMeanwhile(record, item) {
  log.info(
    `Queued message ${item.queueId} of conversation ${record.id} was already in the conversation: not given back`
  );
  if (!record.dropped) {
    record.endedSeq += 1;
    publish(record.id);
  }
}

// Restores `contents` (composer items) for the conversation of `record`
// after every hand-back of that conversation asked before, whatever order
// their DELETEs answer in: what the user took out first lands first.
// `contentsOf` turns the decisions into what comes back.
function chainHandBack(record, decisions, contentsOf) {
  const previous = record.handBacks ?? Promise.resolve();
  const run = previous
    .then(() => Promise.all(decisions))
    .then((outcomes) => {
      const back = contentsOf(outcomes);
      if (back.length > 0 && alive(record)) {
        queueRestore(record.composerKey, composerContentOf(back));
      }
    })
    .catch((error) => {
      log.error(`Queued messages of conversation ${record.id} could not be given back`, error);
    })
    .finally(() => {
      if (record.handBacks === run) {
        record.handBacks = null;
      }
    });
  record.handBacks = run;
  return run;
}

// A failed answer stops a queue: its messages come back into their
// conversation's composer (now, or when one mounts), in order.
function returnQueueToComposer(record) {
  handBack(record, takeQueue(record));
}

const sameStatusEntry = (a, b) =>
  a &&
  b &&
  a.status === b.status &&
  a.queued === b.queued &&
  a.titleDraft === b.titleDraft &&
  a.approvalKnown === b.approvalKnown;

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
  if (record.scope !== "chat") {
    // A side of the Arena has no row in the history: the Arena says its state.
    notify();
    return;
  }
  const entry = {
    status: snapshot.status,
    queued: record.queue.length,
    titleDraft: record.titleDraft,
    approvalKnown: record.approvalKnown,
  };
  if (!sameStatusEntry(statusesCache.get(key), entry)) {
    statusesCache = new Map(statusesCache);
    statusesCache.set(key, entry);
  }
  notify();
}

// ---------------------------------------------------------------------------
// The coalescing window (#618): the first token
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
// First-turn probe (one GET per conversation and session, skipped once a turn
// has run): whether this is the conversation's first exchange — no persisted
// row before this turn, which drives the first-reply hint AND the title (plan
// M6: a greeting that keeps the default name is never re-titled, while a
// conversation emptied by a take-back has no rows and is titled again).
// Derived here, never passed by the caller. The detail endpoint carries the
// rows, so one request answers everything. On a probe failure the turn runs
// untitled and unhinted — degraded, and the /query that follows would say
// what is wrong.
async function probeConversation(record, signal) {
  if (record.probeSettled) {
    return { first: false, title: false };
  }
  try {
    const res = await request(`${API_BASE_URL}/conversations/${record.id}`, { signal });
    const conversation = res.ok ? await res.json() : null;
    noteConversation(conversation);
    const first = Boolean(
      conversation && Array.isArray(conversation.messages) && conversation.messages.length === 0
    );
    const title = Boolean(
      first && conversation.name === DEFAULT_CONVERSATION_NAME && !conversation.ephemeral
    );
    if (conversation && !first) {
      record.probeSettled = true;
    }
    // The hint is about a model being loaded: a cloud one is not.
    const cloud = Boolean(conversation?.provider);
    return { first: first && !cloud, title, cloud };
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
// A cloud provider answers requests side by side and has no such slot: there
// the title starts once the question is written (`titleBesideAnswer`).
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
      const { done, value } = await readChunk(reader);
      titleDone = done;
      if (done) {
        break;
      }
      fullTitle += decoder.decode(value, { stream: true });
      record.titleDraft = fullTitle.trim() || null;
      publish(record.id);
    }
  } catch (error) {
    if (signal?.aborted) {
      // The user left or deleted the conversation: the caller says so once.
      throw error;
    }
    log.error("Title generation failed", error);
  }
}

// The title of a cloud conversation, asked for as soon as its first question is
// written and never waited for: it may end after the answer, and a Stop leaves
// it. What takes its message away (a take-back that empties the conversation, a
// delete) ends it.
function titleBesideAnswer(record, question) {
  const title = new AbortController();
  record.titleAbort = title;
  streamTitle(record, question, title.signal).catch(() => {
    log.info(`Title of conversation ${record.id} abandoned: its message is gone`);
  });
}

// A take-back emptied the conversation: what its title names is gone, and the
// next first message gets one.
function titleAgain(record) {
  record.titleAbort?.abort();
  record.titleDraft = null;
  record.probeSettled = false;
}

// ---------------------------------------------------------------------------

// The record of a stored message of the user from its content: its readable
// text, the documents its `[file_path:...]` markers name, and the images its
// `[image_path:...]` markers name, read again from their files (an image that
// cannot be read is left out).
const recordOfContent = (content) =>
  readMessageRecord({
    attachments: {
      question: getDisplayContent(content),
      image_paths: getImagePaths(content),
      attachments: [...content.matchAll(/\[file_path:([^\]]+)\]/g)].map((match) =>
        decodeMarkerPath(match[1])
      ),
    },
  });

// What the page reads of a message that slipped into the answer.
const injectedView = ({ queueId, userMessageId, user, notices }) => ({
  queueId,
  userMessageId,
  user,
  notices,
});

// The notices of a message that slipped into the answer: `{kind, params}`
// each, as the backend stores them in the row's trace (a bare string is a
// kind without params). Anything else is not a notice.
const injectedNoticesOf = (notices) =>
  Array.isArray(notices)
    ? notices
        .map((notice) => {
          if (typeof notice === "string") {
            return { kind: notice, params: {} };
          }
          if (notice && typeof notice.kind === "string") {
            const params = notice.params && typeof notice.params === "object" ? notice.params : {};
            return { kind: notice.kind, params };
          }
          return null;
        })
        .filter(Boolean)
    : [];

// `user_injected`: queued messages the backend sent into the answer being
// written (at a tool boundary of this conversation's answer), committed as
// rows of the conversation before the event. Each leaves the queue: it posts
// nothing, and its mirror row went with the backend's commit. Its bubble
// shows between the live question and its answer, where a reload puts it
// (row ids increase), with its notices; a message this window no longer
// holds (taken out while its DELETE was on its way) shows from the event's
// content. A message already listed is not listed twice.
function injectQueued(record, live, items) {
  if (!Array.isArray(items)) {
    return;
  }
  for (const entry of items) {
    const userMessageId = entry?.user_message_id;
    if (
      typeof userMessageId !== "number" ||
      live.injected.some((injected) => injected.userMessageId === userMessageId)
    ) {
      continue;
    }
    const queueId = typeof entry.queue_id === "string" ? entry.queue_id : null;
    const queued = queueId ? record.queue.find((item) => item.queueId === queueId) : undefined;
    if (queued) {
      markStarted(queued);
      queued.ticket?.slipped.add(record.id);
      queued.cancelled = true;
      record.queue = record.queue.filter((item) => item !== queued);
    }
    // A message taken out of the queue whose DELETE came too late: its
    // record is the window's, and its late answer gives nothing back.
    const known = queued ?? (queueId ? record.withdrawn.get(queueId) : undefined);
    if (known) {
      known.injected = true;
    }
    if (queueId) {
      knownQueueIds.add(queueId);
    }
    const content = typeof entry.content === "string" ? entry.content : "";
    live.injected.push({
      queueId,
      userMessageId,
      user: known
        ? userBubbleOf(known)
        : { content, images: [], imagePaths: [], attachmentNames: [] },
      notices: injectedNoticesOf(entry.notices),
      // What the composer gets back should the answer be taken back: the
      // window's record, or the one the stored content's markers name (its
      // images read again from their files).
      composer: known ? composerItemOf(known) : recordOfContent(content),
    });
    record.maxKnownRowId = Math.max(record.maxKnownRowId ?? 0, userMessageId);
  }
}

// The reason of a 409 refused before anything was written: the turn's
// `client_turn_id` already names a turn of its conversation (`TURN_ID_REUSED`
// in backend/src/domains/conversations/services.py), or its `queue_id` names
// no queued message (`QUEUE_ITEM_GONE`). Null for any other answer.
async function refusalReason(response) {
  if (response.status !== 409 || typeof response.json !== "function") {
    return null;
  }
  try {
    const body = await response.json();
    return body?.error?.detail?.reason ?? null;
  } catch {
    // An unreadable body is no known refusal: the generic failure path says it.
    return null;
  }
}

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

    // An edit or a regenerate rewrites a conversation that has messages, and
    // a card's answer resumes one: never a first exchange, never titled.
    if (!isRewrite(item) && !item.resume) {
      // The preparation (the first-turn probe and the title) answers to its
      // own signal: Stop during it abandons the title but still sends the
      // message, so the question is persisted and carries the interrupted
      // marker (`stop`). Every other abort ends the whole turn.
      try {
        const probe = await probeConversation(record, live.prep.signal);
        live.firstReply = probe.first;
        publish(id);
        if (probe.title && probe.cloud) {
          live.titleQuestion = item.question;
        } else if (probe.title) {
          await streamTitle(record, item.question, live.prep.signal);
        }
      } catch (error) {
        if (controller.signal.aborted || !live.prep.signal.aborted) {
          throw error;
        }
        log.info(
          `Preparation of the turn of conversation ${id} stopped: the message is sent anyway`
        );
      }
      if (live.prep.signal.aborted) {
        // A title cut short names nothing.
        record.titleDraft = null;
        publish(id);
      }
    }

    // A card's answer is a turn of its own route, read like /query.
    const url = item.resume
      ? `${API_BASE_URL}/conversations/${id}/approvals/${encodeURIComponent(item.resume.approvalId)}`
      : `${API_BASE_URL}/conversations/${id}/query`;
    const res = await request(url, {
      method: "POST",
      signal: controller.signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(
        item.resume
          ? { decision: item.resume.answer, reason: item.resume.reason }
          : item.regenerate
            ? {
                // The backend rebuilds the question from its stored row: the
                // request carries no question, images or attachments, and a
                // regenerate is never mirrored to the backend's queue.
                regenerate: true,
                regenerate_user_message_id: item.regenerate.userMessageId,
                client_turn_id: item.turnId,
              }
            : item.edit
              ? {
                  // The edited message's new content, sent like a message
                  // (never mirrored), in place of the message it names.
                  edit_of_message_id: item.edit.userMessageId,
                  question: item.question,
                  images: item.images,
                  image_paths: item.imagePaths,
                  attachments: item.attachmentPaths,
                  client_turn_id: item.turnId,
                }
              : {
                  question: item.question,
                  images: item.images,
                  image_paths: item.imagePaths,
                  attachments: item.attachmentPaths,
                  // The turn's id on this side (backend contract): the `turn`
                  // event echoes it with the persisted user row's id.
                  client_turn_id: item.turnId,
                  // The mirror row this message leaves, deleted with the
                  // question's write (absent for a message never mirrored).
                  queue_id: item.persisted ? item.queueId : undefined,
                }
      ),
    });
    const refusal = res.ok ? null : await refusalReason(res);

    if (res.ok) {
      // The stream was read: its end may clear the amber memory warning (a
      // refused or unsent turn says nothing about the machine's margin).
      live.streamed = true;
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
          // An edit or a regenerate the backend refused wrote nothing: no red
          // bubble, a notice and the old rows back (the `done` that follows
          // is empty).
          if (isRewrite(item) && evt.t === "error" && refusalsOf(item).includes(evt.refused)) {
            log.info(`${rewriteKind(item)} in conversation ${id} refused: ${evt.refused}`);
            live.refusal = evt.refused;
            return undefined;
          }
          live.eventSeen = true;
          if (item.resume && evt.t === "error" && evt.refused === APPROVAL_NOT_PENDING) {
            // Another gesture answered the card between the backend's check
            // and this stream: nothing was changed, as with the 409.
            log.info(
              `Permission request ${item.resume.approvalId} of conversation ${id} was already answered`
            );
            live.persistedNothing = true;
            live.approvalGone = true;
            return undefined;
          }
          if (evt.t === "error" && evt.refused === QUEUE_ITEM_GONE) {
            // Already sent, or put back by a settle: nothing was written,
            // and the turn leaves the thread (`finalizeTurn`).
            live.queueItemGone = true;
            return undefined;
          }
          if (evt.t === "user_injected") {
            // Queued messages slipped into this answer: never the model
            // speaking, so the answer's own state (the typing indicator
            // included) is untouched.
            injectQueued(record, live, evt.items);
            paint.now();
            return undefined;
          }
          if (live.titleQuestion && evt.t === "turn") {
            titleBesideAnswer(record, live.titleQuestion);
            live.titleQuestion = null;
          }
          // Per line: one O(1) reduction, no accumulator read (the snapshot
          // is computed once per coalesced publish).
          const { flush, immediate, done } = acc.apply(evt);
          if (live.stopRequested) {
            // Stop came before the backend named the turn: it has persisted
            // the question by now, so the turn ends here, with its marker.
            controller.abort();
          }
          if (evt.t === "memory_warning") {
            record.memoryWarning = {
              reason: evt.reason,
              footprintBytes: evt.footprint_bytes,
            };
          } else if (evt.t === "error" && evt.code) {
            record.engineFailure = { code: evt.code, raw: evt.raw };
          }
          if (flush === "coalesce") {
            paint.coalesce(immediate);
          } else {
            paint.now();
          }
          return done;
        });
      } catch (streamError) {
        if (leftByUser()) {
          log.info(`Answer of conversation ${id} abandoned: the user left or deleted it`);
        } else if (backendGate && acc.view().userMessageId !== null) {
          // A restart the user asked for (the engine switch) took the
          // backend before the stream ended. The backend saves the answer
          // as interrupted when it is asked to stop (#817): the turn stays
          // as a Stop leaves it, no red line, until the new backend says
          // whether the answer row is there (`verifyRestartCut`). A question
          // it never wrote falls through to the lost path and comes back to
          // the composer.
          log.info(`Answer of conversation ${id} cut by a backend restart: kept as interrupted`);
          live.restartCut = streamError;
        } else {
          log.error("Streaming error during response generation", streamError);
          acc.connectionLost();
          paint.now();
        }
      }
    } else if (item.resume) {
      // The card's answer went nowhere: nothing was written. Already answered
      // (a second click, another window): the conversation is read again,
      // nothing is said. Any other failure brings the card back, with a word.
      live.persistedNothing = true;
      if (refusal === APPROVAL_NOT_PENDING) {
        log.info(
          `Permission request ${item.resume.approvalId} of conversation ${id} was already answered`
        );
        live.approvalGone = true;
      } else {
        log.error("Server error while answering a permission request", { status: res.status });
        live.approvalFailed = true;
      }
    } else if (isRewrite(item)) {
      // Refused by the pre-check (409 with a reason) or failed outright: the
      // backend rewrote nothing either way.
      const reason = refusalsOf(item).includes(refusal) ? refusal : null;
      if (reason) {
        log.info(`${rewriteKind(item)} in conversation ${id} refused: ${reason}`);
      } else {
        log.error(`Server error during ${rewriteKind(item).toLowerCase()}`, {
          status: res.status,
        });
      }
      live.refusal = reason ?? REGENERATE_FAILED;
    } else if (refusal === QUEUE_ITEM_GONE) {
      live.persistedNothing = true;
      live.queueItemGone = true;
    } else if (refusal === TURN_ID_REUSED) {
      // Refused before anything was written: nothing to store, not a defect.
      log.warn(`Message to conversation ${id} refused: its turn id was already used`);
      live.persistedNothing = true;
      acc.refusedTurnReuse();
      paint.now();
    } else {
      // The backend refused the request outright (500/503/404/422): it
      // persisted NOTHING — no user row, no answer. The red failure lives in
      // the store's tail alone until a refetch lands; writing an error row
      // from here (the old store_error_message POST) would store an orphan
      // answer with no question.
      log.error("Server error during response generation", { status: res.status });
      live.persistedNothing = true;
      acc.httpFailure();
      paint.now();
    }
  } catch (error) {
    if (leftByUser()) {
      log.info(`Message to conversation ${id} abandoned: the user left or deleted it`);
    } else if (item.resume && !live.streamed) {
      // The answer never reached the backend: the card comes back.
      log.error("Failed to send the answer to a permission request", error);
      live.persistedNothing = true;
      live.approvalFailed = true;
    } else if (isRewrite(item) && !live.streamed) {
      // The request never got an answer: nothing was rewritten.
      log.error(`Failed to send the ${rewriteKind(item).toLowerCase()}`, error);
      live.refusal = REGENERATE_FAILED;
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
  const {
    acc,
    turnId,
    streamed,
    persistedNothing,
    refusal,
    retracted,
    stopRequested,
    queueItemGone,
    restartCut,
    injected,
    approvalGone,
    approvalFailed,
  } = record.live;
  const final = acc.finalView();
  // The turn ended before the backend named its question (refused, taken
  // back or stopped during its preparation, its connection lost, its backend
  // restarted): the question was not written, so its mirror row would come
  // back at the next start as a sent message. A row the question's write
  // consumed is never asked for, nor one of a conversation deleted (its rows
  // went with it).
  if (final.userMessageId === null && !queueItemGone && !record.dropped) {
    forgetMirror(item);
  }
  record.live = null;
  engineVersionCounter += 1;
  if (retracted) {
    // The user took this message back (`retract`): nothing of the turn
    // settles into the thread, it is not an exchange that ran (the title
    // probe stays armed) and `retract` raises the refetch signal itself once
    // the backend has removed the rows.
    record.unseen = null;
    publish(record.id);
    return;
  }
  if (queueItemGone) {
    // The queued message had already been sent, or put back by a settle:
    // nothing was written, so nothing of the turn settles. The page reads the
    // rows again (where the message already is), the notice says why, and
    // the queue goes on. An answer of this conversation still unseen stays
    // unseen: nothing new ended.
    log.warn(`Queued message of conversation ${record.id} was no longer queued: not sent again`);
    record.probeSettled = true;
    if (!record.dropped) {
      sayQueue(record, "gone");
      record.endedSeq += 1;
    }
    publish(record.id);
    return;
  }
  if (item.resume) {
    if (record.deciding === item.resume.approvalId) {
      record.deciding = null;
    }
    if (record.resumeItem === item) {
      record.resumeItem = null;
    }
  }
  if (approvalFailed && !record.dropped) {
    // The card's answer never reached the backend: the card is answerable
    // again, and says the answer could not be sent.
    record.pendingApproval = item.resume.pending;
    record.approvalFailed = true;
    touchApproval(record);
    publish(record.id);
    return;
  }
  if (approvalGone && !record.dropped) {
    // The card was answered elsewhere: the page reads the conversation again
    // (its rows and whether another card waits), and the held messages go.
    record.pendingApproval = null;
    record.approvalKnown = false;
    openApprovalHold(record);
    touchApproval(record);
    record.endedSeq += 1;
    publish(record.id);
    return;
  }
  // A failed answer stops the queue (never the user's own stop): this
  // conversation's queued messages come back into its composer, and when
  // the model itself cannot run, every conversation's do — the next message
  // would fail the same way.
  const failedHere = final.sawError && !aborted && !backendGate;
  // What a side's failure does to the Arena's prompts is the Arena's to say
  // (`announceEnd`): the other sides may answer.
  const isChat = record.scope === "chat";
  if (isChat && failedHere && final.engineFailure) {
    [...records.values()]
      .filter((other) => other !== record && other.scope === "chat")
      .forEach(returnQueueToComposer);
  }
  // A message whose turn ended, for a reason that is not the user's, before
  // the backend wrote its question (the connection lost, the backend
  // restarted, its turn id refused, the request refused) is never lost: it
  // comes back into its composer, first, with its images and documents, the
  // red line staying in the thread. A take-back restores through the page,
  // and a Stop still sends the message (saved as interrupted).
  const lost =
    final.sawError &&
    final.userMessageId === null &&
    !isRewrite(item) &&
    !item.resume &&
    !queueItemGone &&
    !aborted &&
    !record.dropped;
  const back = lost && isChat ? [composerItemOf(item)] : [];
  if (isChat && failedHere) {
    handBack(record, takeQueue(record), back);
  } else if (back.length > 0) {
    queueRestore(record.composerKey, composerContentOf(back));
  }
  // A turn that posted /query ran on the conversation: it is no first
  // exchange any more, whatever the title stream produced.
  if (streamed) {
    record.probeSettled = true;
  }
  // The persisted row ids the backend named: a later queued turn's coverage
  // baseline starts above them (an earlier identical message never covers it).
  if (final.userMessageId !== null || final.assistantMessageId !== null) {
    record.maxKnownRowId = Math.max(
      record.maxKnownRowId ?? 0,
      final.userMessageId ?? 0,
      final.assistantMessageId ?? 0
    );
  }
  if (record.dropped) {
    // The conversation is gone (deleted, or an ephemeral one left): nothing
    // to keep, nobody to tell beyond the engine version.
    notify();
    return;
  }
  // A regenerate that never saw its `turn` event (refused, stopped, or lost
  // before the backend rewrote anything) wrote nothing: no bubble to keep, the
  // old rows come back and the page reads them again. A refusal or a failure
  // says why; a stop the user asked for says nothing, and the question stays
  // in the thread (nothing returns to the composer).
  // An edit that wrote nothing ends the same way, and the content the user
  // typed goes back into the composer, stopped or not: nothing typed is lost.
  if (isRewrite(item) && (refusal || final.userMessageId === null)) {
    record.settled = null;
    record.hidden = null;
    // A stop the user asked for wins over any refusal or failure: it says
    // nothing. A dropped connection after the backend answered is not known
    // to have changed nothing.
    const userStopped = aborted || stopRequested;
    const notice = userStopped
      ? null
      : (refusal ?? (final.sawError ? (streamed ? REGENERATE_UNSURE : REGENERATE_FAILED) : null));
    if (item.edit) {
      record.editNotice = notice;
      queueRestore(record.composerKey, composerContentOf([composerItemOf(item)]));
    } else {
      record.regenerateNotice = notice;
    }
    record.endedSeq += 1;
    record.unseen = null;
    publish(record.id);
    return;
  }
  if (isRewrite(item)) {
    record.hidden = { ...hiddenRowsOf(item), newUserId: final.userMessageId };
  }
  record.settled = {
    turnId,
    baselineRowId: item.baselineRowId,
    user: userBubbleOf(item),
    assistant: {
      content: final.content,
      trace: final.trace,
      streaming: false,
    },
    userMessageId: final.userMessageId,
    assistantMessageId: final.assistantMessageId,
    // The queued messages that slipped into this answer, until a refetch
    // covers them.
    injected: injected.map(injectedView),
    // Ended without `done` (stopped, connection lost): what the backend
    // persisted for the answer is authoritative and never matches the
    // accumulated text — the page covers it by position, not content.
    completed: final.sawDone,
    // The backend persisted nothing at all (a refusal before the stream):
    // the page releases this settled turn at the first refetch.
    transient: Boolean(persistedNothing),
    // A card's answer: the paused row it continued.
    resume: resumeView(item),
  };
  // The answer paused on a card (`approval_request`, then `done`): the
  // conversation waits for the user. Its queued messages hold until the card
  // is answered and that answer has ended. A card's answer that ended any
  // other way (answered, failed, stopped) leaves nothing waiting.
  const paused =
    final.sawDone && !final.sawError && !aborted && !stopRequested
      ? openApprovalRequest(final.trace)
      : null;
  if (paused) {
    record.pendingApproval = {
      approval_id: paused.approval_id,
      assistant_message_id: final.assistantMessageId,
      mode: paused.mode ?? null,
      calls: Array.isArray(paused.calls) ? paused.calls : [],
    };
    record.pausedTicket = item.ticket ?? null;
    record.approvalKnown = true;
    record.approvalFailed = false;
    closeApprovalHold(record);
    touchApproval(record);
  } else if (item.resume) {
    record.pendingApproval = null;
    record.approvalKnown = true;
    openApprovalHold(record);
    touchApproval(record);
  } else if (final.sawDone) {
    // An answer that ended without a card leaves none waiting.
    record.approvalKnown = true;
  }
  // A Stop that landed as the answer paused: the backend holds the card the
  // stream already named, and Stop is a refusal, so it is refused like a
  // Stop on a waiting card (the history's indicator then agrees).
  const stoppedOnCard =
    !paused && (aborted || stopRequested) && !record.dropped
      ? openApprovalRequest(final.trace)
      : null;
  if (stoppedOnCard) {
    record.pendingApproval = {
      approval_id: stoppedOnCard.approval_id,
      assistant_message_id: final.assistantMessageId,
      mode: stoppedOnCard.mode ?? null,
      calls: Array.isArray(stoppedOnCard.calls) ? stoppedOnCard.calls : [],
    };
    // The queued messages wait for the refusal (`stopApproval` releases them):
    // one sent first would refuse the card as a new message, not as the Stop.
    closeApprovalHold(record);
    void stopApproval(record.id);
  }
  if (restartCut) {
    restartCuts.set(record.id, { turnId, error: restartCut });
  }
  // A turn that REALLY ended (`done`, no error) with no memory warning
  // clears the amber block: the margin recovered (compaction sufficed, or
  // the model changed). A refusal, a stop or a lost connection says nothing
  // about the machine and leaves the warning alone.
  if (final.sawDone && !final.sawError && !final.sawMemoryWarning) {
    record.memoryWarning = null;
  }
  if (!persistedNothing) {
    record.endedSeq += 1;
  }
  // The turn ended out of sight (another conversation, another page, a
  // hidden window): the sidebar says so until the conversation is viewed. A
  // turn the user aborted is not an unseen answer.
  const seen = viewing === record.id && !(typeof document !== "undefined" && document.hidden);
  // A paused answer is not an answer: its conversation says it waits instead.
  record.unseen = !isChat || seen || aborted || paused ? null : final.sawError ? "error" : "done";
  publish(record.id);
  // Announced at every end that is not the user's doing: an answer, or a
  // failure (a red dot) — including a turn refused before its stream or lost
  // before its question was written. Never a stop (asked before or after the
  // first event), nor an answer cut by a backend restart the user asked for
  // (the engine switch holds the queue meanwhile); a take-back, a queued
  // message no longer queued, a deleted conversation and a refused regenerate
  // returned above.
  if (!aborted && !stopRequested && !backendGate) {
    // After the publication: a listener reads the statuses this end set.
    announceEnd(record.scope, {
      id: record.id,
      outcome: paused ? "approval" : final.sawError ? "failed" : "answered",
      content: final.content,
      queued: record.queue.length,
      titleDraft: record.titleDraft,
      ...(isChat ? {} : { ticket: item.ticket ?? null, lost }),
    });
  } else if (!isChat && lost && !backendGate) {
    // Stopped before its first event, then refused: a conversation gave the
    // message back above; the Arena decides over all the sides.
    announceEnd(record.scope, {
      id: record.id,
      outcome: "failed",
      ticket: item.ticket ?? null,
      lost,
      stopped: true,
    });
  }
}

function announceEnd(scope, event) {
  endListeners.forEach((heard, listener) => {
    if (heard !== scope) {
      return;
    }
    try {
      listener(event);
    } catch (error) {
      // A listener's defect must not keep the turn from ending (the slot is
      // released after this): recorded here, where it is caught.
      log.error("A turn-ended listener failed", error);
    }
  });
}

async function dispatch(record, item) {
  // The queued messages a previous page left are put back first (once per
  // page load, queueSettle.js): a message sent now lands after them.
  const settling = whenQueueSettled();
  if (settling) {
    await settling;
  }
  // While a card waits in this conversation, its queued messages hold here,
  // without the slot (another conversation may answer meanwhile); the card's
  // own answer never holds.
  // A message adopted from the backend's queue (a reload, another window)
  // waits until this window knows whether a card waits here.
  if (item.adopted && !record.approvalKnown) {
    await ensureApprovalKnown(record);
  }
  let release;
  for (;;) {
    while (record.approvalHold && !item.resume && !item.cancelled && !record.dropped) {
      await record.approvalHold.promise;
    }
    release = await requestSlot(record.scope, record.id);
    if (!record.approvalHold || item.resume || item.cancelled || record.dropped) {
      break;
    }
    release();
  }
  // A DELETE is in flight for this conversation: the item keeps its place in
  // the queue (the delete may fail) but posts nothing meanwhile, and the slot
  // waits with it — the backend is busy deleting anyway.
  if (record.deleteGate) {
    await record.deleteGate.promise;
  }
  if (record.retractGate) {
    await record.retractGate.promise;
  }
  // The backend is restarting: the message keeps its place and the slot.
  while (backendGate) {
    await backendGate.promise;
  }
  // A queued message is sent once its mirror exists (or could not be
  // written): /query then names the row it consumes.
  if (item.mirror) {
    await item.mirror;
  }
  // Rows a failed DELETE left behind go before anything new is sent (for a
  // bounded time: a DELETE that hangs never holds the message).
  await retryPendingDeletesBriefly();
  if (item.cancelled || record.dropped) {
    release();
    return;
  }
  record.queue = record.queue.filter((queued) => queued !== item);
  markStarted(item);
  // A queued item was sent before the earlier turns persisted their rows:
  // its coverage baseline rises to the ids they reported, so an earlier
  // identical message never covers this one's bubbles.
  if (record.maxKnownRowId !== undefined && record.maxKnownRowId !== null) {
    item.baselineRowId = Math.max(item.baselineRowId ?? 0, record.maxKnownRowId);
  }
  if (item.resume) {
    // The card is answered from here on; kept on the item, it comes back if
    // the answer cannot be sent.
    item.resume.pending = record.pendingApproval;
    record.pendingApproval = null;
    record.approvalFailed = false;
  }
  record.live = {
    item,
    turnId: item.turnId,
    controller: new AbortController(),
    acc: createTurnAccumulator({ conversationId: record.id }),
    firstReply: false,
    streamed: false,
    persistedNothing: false,
    refusal: null,
    prep: new AbortController(),
    eventSeen: false,
    // The question a title is still to be asked for (a cloud conversation).
    titleQuestion: null,
    stopRequested: false,
    queueItemGone: false,
    // The stream error of an answer a backend restart cut after its
    // question was written (kept as interrupted until verified), or null.
    restartCut: null,
    // The queued messages that slipped into this answer (`user_injected`).
    injected: [],
    // A card's answer the backend refused as already answered, or that
    // never reached it.
    approvalGone: false,
    approvalFailed: false,
  };
  const { prep, controller: turnController } = record.live;
  turnController.signal.addEventListener("abort", () => prep.abort());
  if (item.stopWhenStarted) {
    // Stopped while it waited (`stopWhenStarted`): sent, and stopped at the
    // backend's first event, as `stop` does before one.
    record.live.stopRequested = true;
    prep.abort();
  }
  if (isRewrite(item)) {
    record.hidden = { ...hiddenRowsOf(item), newUserId: null };
  }
  publish(record.id);
  // The backend's queue is read again at every turn start: a row this
  // window does not know shows as a waiting message (`reconcileQueue`).
  reconcileQueue(record.id);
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
 * Sends a turn. Starts at once when nothing holds the engine, or when the
 * conversation is on a cloud model and answers nothing; otherwise waits its
 * turn — behind this conversation's own turn or another one's — and
 * dispatches by itself, page mounted or not. `baselineRowId` is the highest
 * persisted row id the caller saw at send time: only rows NEWER than it may
 * cover this turn's bubbles (#303 — an old row with the same text never hides
 * a re-sent message).
 *
 * Returns where the message went, which the notice near the composer says
 * (`queueNotice`): "started", "queuedHere" (behind this conversation's own
 * answer or queued messages, or a take-back or delete in flight here),
 * "queuedBehind" (another conversation holds the engine),
 * "queuedBehindArena", or "waiting" (the previous page's settle or a backend
 * restart: no notice). Every message that does not start at once shows as
 * queued and is mirrored to the backend before it can be sent.
 *
 * A prompt of the Arena goes to several sides: each send names its turn
 * (`turnId`) and carries the prompt's `ticket`, `{started, slipped}`, shared
 * by its sides: `started` once one side answers it, `slipped` the ids of the
 * sides where it slipped into the answer being written (`user_injected`).
 */
export function send(
  id,
  {
    question,
    images = [],
    imagePaths = [],
    attachments = [],
    baselineRowId = null,
    turnId = newTurnId(),
    ticket = null,
  } = {}
) {
  const record = ensureRecord(id);
  record.dropped = false;
  // What the message waits for, from the real situation: whoever holds the
  // engine first (another conversation, the Arena), else what holds this
  // conversation (its own answer or queue, a take-back or a delete in
  // flight), else the whole app (the previous page's settle, a backend
  // restart). Every message that waits shows as queued and is mirrored.
  const holder = getSlotHolder(record.id);
  let placement = "started";
  if (holder?.scope === "arena") {
    placement = "queuedBehindArena";
  } else if (holder && holder.key !== record.id) {
    placement = "queuedBehind";
  } else if (
    holder ||
    record.live ||
    record.queue.length > 0 ||
    record.retractGate ||
    record.deleteGate ||
    record.approvalHold
  ) {
    placement = "queuedHere";
  } else if (backendGate || whenQueueSettled()) {
    placement = "waiting";
  }
  const queueId = newTurnId();
  knownQueueIds.add(queueId);
  const item = {
    turnId,
    // The mirror row's name, distinct from the turn's.
    queueId,
    ticket,
    question,
    images,
    imagePaths,
    attachmentPaths: attachments,
    baselineRowId,
    cancelled: false,
    // The mirror's creation (a promise), and whether the row exists.
    mirror: null,
    persisted: false,
  };
  record.queue.push(item);
  if (placement !== "started") {
    if (placement !== "waiting") {
      sayQueue(record, placement);
    }
    mirrorQueuedItem(record, item);
  }
  publish(record.id);
  dispatch(record, item);
  return placement;
}

/**
 * "Regenerate the answer": answers a message of the conversation again, the
 * last one or any earlier one (everything after it leaves). A turn like
 * `send` (it takes the engine slot, and waits behind other conversations'
 * turns the same way), whose request names the message's row instead of
 * carrying it. `question`, `images` and `attachmentNames` are that row's, for
 * the bubble the tail shows; `baselineRowId` is the newest row the caller
 * saw: the rows from `userMessageId` up to it are the old exchanges, hidden
 * from the thread until the new one is in.
 */
export function regenerate(
  id,
  { userMessageId, question = "", images = [], attachmentNames = [], baselineRowId = null } = {}
) {
  const record = ensureRecord(id);
  record.dropped = false;
  record.regenerateNotice = null;
  const item = {
    turnId: newTurnId(),
    question,
    images,
    imagePaths: [],
    attachmentPaths: [],
    attachmentNames,
    baselineRowId,
    regenerate: { userMessageId },
    cancelled: false,
  };
  record.queue.push(item);
  publish(record.id);
  dispatch(record, item);
}

/**
 * "Edit this message": the message of row `editOfMessageId` and everything
 * after it leave the conversation, and the edited content takes its place as
 * a new turn. A turn like `send` (the engine slot, the wait behind other
 * conversations' turns), whose request names the edited row
 * (`edit_of_message_id`) and carries the content as a message does:
 * `question`, `images` (data URLs) with their `imagePaths`, and the
 * documents' `attachments` (paths). `baselineRowId` is the newest row the
 * caller saw: the rows from the edited one up to it are hidden from the
 * thread until the new message is in. An edit that writes nothing (refused,
 * failed, cut before the backend named its turn) brings them back, says why
 * (`editNotice`) and hands the content back to the composer.
 */
export function edit(
  id,
  {
    editOfMessageId,
    question = "",
    images = [],
    imagePaths = [],
    attachments = [],
    baselineRowId = null,
  } = {}
) {
  const record = ensureRecord(id);
  record.dropped = false;
  record.editNotice = null;
  const item = {
    turnId: newTurnId(),
    question,
    images,
    imagePaths,
    attachmentPaths: attachments,
    baselineRowId,
    edit: { userMessageId: editOfMessageId },
    cancelled: false,
  };
  record.queue.push(item);
  publish(record.id);
  dispatch(record, item);
}

/**
 * Cancels this conversation's edit or regenerate waiting for its turn
 * (nothing was sent). Returns the edits' content, `{question, images,
 * imagePaths, attachments}` each, for the composer: what the user typed is never lost; a regenerate carries nothing.
 */
export function cancelQueuedRewrite(id) {
  const record = records.get(String(id));
  if (!record || !record.queue.some(isRewrite)) {
    return [];
  }
  const edits = record.queue.filter((item) => item.edit).map(composerItemOf);
  record.queue.forEach((item) => {
    if (isRewrite(item)) {
      item.cancelled = true;
    }
  });
  record.queue = record.queue.filter((item) => !isRewrite(item));
  publish(record.id);
  return edits;
}

/**
 * A refetch holds these rows: once the rewritten question's row is among
 * them, the replaced rows are gone from the backend and the thread stops
 * hiding them.
 */
export function coverRegenerate(id, rowIds) {
  const record = records.get(String(id));
  const hidden = record?.hidden;
  if (hidden && hidden.newUserId !== null && rowIds.includes(hidden.newUserId)) {
    record.hidden = null;
    publish(record.id);
  }
}

/** The page said why the regenerate wrote nothing. */
export function clearRegenerateNotice(id) {
  const record = records.get(String(id));
  if (record?.regenerateNotice) {
    record.regenerateNotice = null;
    publish(record.id);
  }
}

/** The page said why the edit wrote nothing. */
export function clearEditNotice(id) {
  const record = records.get(String(id));
  if (record?.editNotice) {
    record.editNotice = null;
    publish(record.id);
  }
}

/**
 * Conversation `id` is a side of the Arena (shared/turns/arenaStore.js): its
 * turns hold the engine under the Arena's name, the sidebar and the system
 * notifications never hear of it, and its messages come back into the composer
 * of `composerKey`.
 */
export function claimForArena(id, composerKey) {
  const record = ensureRecord(id);
  record.scope = "arena";
  record.composerKey = composerKey;
}

/**
 * Stop on a message still waiting its turn that must stay in the thread: when
 * its turn comes it is sent and stopped at once, so its conversation holds the
 * question and its interrupted answer, and no model answers it. The Arena's
 * Stop, for a prompt another side has started. False when `turnId` names no
 * message queued here.
 */
export function stopWhenStarted(id, turnId) {
  const item = records.get(String(id))?.queue.find((queued) => queued.turnId === turnId);
  if (!item) {
    return false;
  }
  item.stopWhenStarted = true;
  return true;
}

/** Aborts the live turn (the Stop gesture; also the first step of a delete).
 * The abort is the user's, so it is neither an error nor a red bubble. */
export function stop(id) {
  const live = records.get(String(id))?.live;
  if (!live) {
    return;
  }
  if (live.eventSeen || live.retracted) {
    live.controller.abort();
    return;
  }
  // Nothing of the turn is persisted before the backend's first event. The
  // title is abandoned, but the message still goes out and the turn ends at
  // that first event: the question and its "Answer interrupted" marker are
  // saved, and the title is never stored.
  live.stopRequested = true;
  live.prep.abort();
}

/**
 * Answers the card this conversation's answer paused on: `answer` one of
 * "allow_once", "allow_conversation", "allow_always", "refuse" (with the
 * user's `reason`, for the model, or null). The answer is a turn of the
 * conversation like a message (`POST .../approvals/{approval_id}`, read like
 * /query): it takes the engine slot, its stream continues the paused answer
 * (`priorTrace`, that row's trace, shows above what streams), Stop stops it,
 * and its end is announced. A card already answered elsewhere (409) reads the
 * conversation again and says nothing; an answer that cannot be sent brings
 * the card back (`approvalFailed`). Returns false when `approvalId` is not
 * the waiting card, or an answer to it is already on its way.
 */
export function answerApproval(id, { approvalId, answer, reason = null, priorTrace = [] } = {}) {
  const record = records.get(String(id));
  const pending = record?.pendingApproval;
  if (!pending || pending.approval_id !== approvalId || record.deciding !== null) {
    return false;
  }
  record.dropped = false;
  record.deciding = approvalId;
  record.approvalFailed = false;
  const item = {
    turnId: newTurnId(),
    question: "",
    images: [],
    imagePaths: [],
    attachmentPaths: [],
    attachmentNames: [],
    baselineRowId: null,
    resume: {
      approvalId,
      answer,
      reason: reason || null,
      assistantMessageId: pending.assistant_message_id ?? null,
      priorTrace: Array.isArray(priorTrace) ? priorTrace : [],
    },
    ticket: record.pausedTicket,
    cancelled: false,
  };
  record.resumeItem = item;
  touchApproval(record);
  publish(record.id);
  dispatch(record, item);
  return true;
}

/**
 * Stop while a card waits: the card is refused (`POST .../approvals/{id}/stop`)
 * and the conversation is read again (its answer then reads as interrupted).
 * An answer to it still waiting for the engine is not sent. A card already
 * answered (409) ends the same way. Resolves whether the card is gone.
 */
export async function stopApproval(id) {
  const record = records.get(String(id));
  const pending = record?.pendingApproval;
  if (!pending) {
    return false;
  }
  const approvalId = pending.approval_id;
  if (record.resumeItem) {
    record.resumeItem.cancelled = true;
    record.resumeItem = null;
  }
  record.deciding = approvalId;
  record.approvalFailed = false;
  touchApproval(record);
  publish(record.id);
  const failed = () => {
    record.deciding = null;
    record.approvalFailed = true;
    publish(record.id);
    return false;
  };
  try {
    const res = await request(
      `${API_BASE_URL}/conversations/${record.id}/approvals/${encodeURIComponent(approvalId)}/stop`,
      { method: "POST" }
    );
    if (!res.ok) {
      if ((await refusalReason(res)) !== APPROVAL_NOT_PENDING) {
        log.error(`Could not stop permission request ${approvalId}`, { status: res.status });
        return failed();
      }
      log.info(
        `Permission request ${approvalId} of conversation ${record.id} was already answered`
      );
    }
  } catch {
    // tracedFetch recorded the request that got no answer; the card stays.
    return failed();
  }
  if (record.pendingApproval?.approval_id === approvalId) {
    record.pendingApproval = null;
  }
  record.deciding = null;
  record.approvalKnown = true;
  openApprovalHold(record);
  touchApproval(record);
  record.endedSeq += 1;
  publish(record.id);
  return true;
}

/** Where the cards' changes stand: taken before a read of the backend, and
 * handed back with what it read (`setPendingApproval`, `syncApprovalsFromList`). */
export function approvalReadMark() {
  return approvalChanges;
}

const pendingOf = (pending) =>
  pending && typeof pending.approval_id === "string"
    ? {
        approval_id: pending.approval_id,
        assistant_message_id: pending.assistant_message_id ?? null,
        mode: pending.mode ?? null,
        calls: Array.isArray(pending.calls) ? pending.calls : [],
      }
    : null;

// Whether a read that started at `since` may change this conversation's
// card: never while a turn of it runs or an answer to the card waits to go
// out, never when the card changed after the read began.
const readMayChange = (record, since) =>
  !record.live && !record.resumeItem && (since === undefined || record.approvalMark <= since);

/**
 * What `GET /conversations/{id}` says of its waiting card (`pending_approval`,
 * null for none), read since `since` (`approvalReadMark()` before the read).
 */
export function setPendingApproval(id, pending, { since } = {}) {
  applyPendingRead(ensureRecord(id), pending, since);
}

function applyPendingRead(record, pending, since) {
  if (!readMayChange(record, since)) {
    return;
  }
  const next = pendingOf(pending);
  record.approvalKnown = true;
  if (next) {
    if (record.pendingApproval?.approval_id !== next.approval_id) {
      record.pendingApproval = next;
      record.approvalFailed = false;
    }
    closeApprovalHold(record);
  } else {
    record.pendingApproval = null;
    record.approvalFailed = false;
    openApprovalHold(record);
  }
  publish(record.id);
}

// Reads the conversation once (`pending_approval`) for a queued message that
// must not be sent before this window knows whether a card waits there. A
// read that fails lets the message go (WARNING): the backend still refuses a
// card a new message supersedes.
function ensureApprovalKnown(record) {
  if (record.approvalKnown) {
    return Promise.resolve();
  }
  if (!record.approvalRead) {
    const since = approvalChanges;
    record.approvalRead = (async () => {
      try {
        const res = await request(`${API_BASE_URL}/conversations/${record.id}`);
        if (!res.ok) {
          log.warn(
            `Could not read whether a card waits in conversation ${record.id} (HTTP ${res.status}): its queued messages go`
          );
          return;
        }
        const body = await res.json();
        applyPendingRead(record, body?.pending_approval ?? null, since);
      } catch (error) {
        log.warn(
          `Could not read whether a card waits in conversation ${record.id}: its queued messages go`,
          error
        );
      } finally {
        record.approvalRead = null;
      }
    })();
  }
  return record.approvalRead;
}

/**
 * The history list says which conversations wait for an approval
 * (`approval_pending`): a card this session still holds that the backend no
 * longer has (refused by a model change, a compaction, another window) goes.
 */
export function syncApprovalsFromList(conversations, { since } = {}) {
  for (const conversation of Array.isArray(conversations) ? conversations : []) {
    if (conversation?.approval_pending !== false) {
      continue;
    }
    const record = records.get(String(conversation.id));
    if (!record || !readMayChange(record, since)) {
      continue;
    }
    if (!record.pendingApproval) {
      // None waits there: a message adopted from its queue may go.
      record.approvalKnown = true;
      continue;
    }
    record.pendingApproval = null;
    record.approvalFailed = false;
    openApprovalHold(record);
    publish(record.id);
  }
}

/**
 * Takes back the live message: the turn is aborted (the title stream
 * included), this conversation's queued messages leave the queue, and the
 * backend removes the exchange by the turn's id (`POST .../turns/{id}/retract`,
 * harmless when nothing was persisted yet; it removes the question and every
 * row after it). Resolves with what the composer gets back, in order: the
 * taken-back message, the messages that slipped into its answer (removed with
 * it), then the queued ones: `{ user, injected, queued, failed, removed }`,
 * each item `{question, images, imagePaths, attachments}`. A queued message
 * the backend no longer held slipped into this answer: it is in `queued` too.
 * The queued ones are waited for at most `TAKE_BACK_DECISION_MS`: one whose
 * DELETE is still undecided then (and those after it) comes back into the
 * composer on its own once decided. `removed` says the backend deleted the exchange (and the pasted
 * images' files with it). `failed` says the backend did not confirm (the exchange may remain in the
 * thread): the content is returned all the same, nothing typed is ever lost.
 * Resolves null when this conversation has no live turn, when `turnId` is not
 * the live turn's, or when the turn is already being taken back. While the
 * request is in flight the thread keeps the message (`retracting`) and the
 * conversation's next message waits for the answer. When the removal
 * emptied the conversation (`title_reset`) the next first message is titled
 * again.
 */
export async function retract(id, turnId) {
  const record = records.get(String(id));
  const live = record?.live;
  // One take-back per turn, and only of the turn the user clicked: a second
  // click, or a click on a turn that has since been replaced, does nothing.
  if (!live || live.retracted || (turnId !== undefined && turnId !== live.turnId)) {
    return null;
  }
  const { item } = live;
  let openGate;
  record.retractGate = {
    promise: new Promise((resolve) => {
      openGate = resolve;
    }),
  };
  record.retracting = { turnId: live.turnId, user: userBubbleOf(item) };
  // What slipped into the answer goes with it: the retract removes the
  // question and every row after it.
  const injectedRecords = live.injected.map((slipped) => slipped.composer);
  let injected = [];
  let failed = false;
  let removed = false;
  let queued = [];
  try {
    // Before the abort: the slot the turn frees must not start a queued
    // item. The backend says, meanwhile, which queued messages come back;
    // one that slipped into this answer comes back too, removed with it.
    const items = takeQueue(record);
    const decisions = items.map((queuedItem) =>
      decideOne(record, queuedItem, { slippedComesBack: true })
    );
    live.retracted = true;
    live.controller.abort();
    record.titleDraft = null;
    publish(record.id);
    try {
      const res = await request(
        `${API_BASE_URL}/conversations/${record.id}/turns/${live.turnId}/retract`,
        { method: "POST" }
      );
      if (res.ok) {
        const body = await res.json().catch(() => ({}));
        removed = body?.removed === true;
        if (body?.title_reset) {
          titleAgain(record);
        }
      } else {
        failed = true;
        log.warn(
          `Taking back the message of conversation ${record.id} failed (HTTP ${res.status})`
        );
      }
    } catch (error) {
      failed = true;
      log.warn(`Taking back the message of conversation ${record.id} failed`, error);
    }
    // Their pasted images went with the removed rows.
    const removedFiles = (taken) => (removed ? withoutPastedImageFiles(taken) : taken);
    injected = (await Promise.all(injectedRecords)).map(removedFiles);
    queued = await decidedWithin(record, items, decisions, TAKE_BACK_DECISION_MS, removedFiles);
  } finally {
    // The page reads the rows again either way (and the sidebar its name).
    record.retracting = null;
    record.retractGate = null;
    openGate();
    record.endedSeq += 1;
    publish(record.id);
  }
  const user = {
    question: item.question,
    images: item.images,
    imagePaths: item.imagePaths,
    attachments: item.attachmentPaths,
  };
  return { user, injected, queued, failed, removed };
}

// How long a take-back waits for the DELETEs of the queued messages it gives
// back (and for this conversation's earlier hand-backs): never longer, so a
// DELETE that does not answer never holds the conversation.
const TAKE_BACK_DECISION_MS = 1500;

// The queued messages of a take-back decided within `bound` ms, in order (all
// come back: `slippedComesBack`, except one its answer's stream showed as
// slipped in, already given back with the answer): the decided ones up to the
// first that is not, for the page to give back with the taken-back message.
// That one and those after it come back later, through the conversation's
// hand-backs, in order, once decided. A message that slipped into the answer
// lost its pasted images with it (`removedFiles`). The take-back does not
// wait longer for a hand-back of this conversation asked before and still
// undecided: that one lands after it.
async function decidedWithin(record, items, decisions, bound, removedFiles) {
  if (items.length === 0) {
    return [];
  }
  const outcomes = decisions.map(() => null);
  decisions.forEach((decision, i) => {
    Promise.resolve(decision).then(
      (outcome) => {
        outcomes[i] = outcome;
      },
      () => {}
    );
  });
  let timer;
  await Promise.race([
    Promise.all([record.handBacks, ...decisions]).catch(() => {}),
    new Promise((resolve) => {
      timer = setTimeout(resolve, bound);
    }),
  ]);
  clearTimeout(timer);
  const contentsOf = (decided, from) =>
    items
      .slice(from)
      .map((item, i) => [item, decided[i]])
      .filter(([, outcome]) => comesBack(outcome))
      .map(([item, outcome]) =>
        outcome === "slippedBack" ? removedFiles(composerItemOf(item)) : composerItemOf(item)
      );
  // An earlier hand-back still pending would land after this one.
  const first = record.handBacks ? 0 : outcomes.indexOf(null);
  const upTo = first === -1 ? items.length : first;
  if (upTo < items.length) {
    log.info(
      `Take-back of conversation ${record.id}: ${items.length - upTo} queued message(s) not decided yet, given back once decided`
    );
    chainHandBack(record, decisions.slice(upTo), (later) => contentsOf(later, upTo));
  }
  return contentsOf(outcomes.slice(0, upTo), 0);
}

/**
 * "Delete" on the last exchange once its turn has ended (1.5.0): the backend
 * removes the conversation's last message and everything after it by the
 * message's turn name (`clientTurnId`, the same retract as a live take-back,
 * `POST .../turns/{id}/retract`). Nothing is aborted: the page offers it only
 * when no turn runs, nothing waits and nothing else is being taken back.
 * While the request is in flight the thread dims the rows from `fromRowId`
 * (`takingBack`) and the conversation's next message waits for the answer.
 * Resolves with `{removed, refused, failed}`: `refused` the reason of a 409
 * (`TAKE_BACK_REFUSALS`: the message is no longer the last one, or it sits in
 * the summarized part), nothing removed; `failed` when the backend did not
 * answer (the exchange may remain). Resolves null when a turn, a queued
 * message, another take-back or a delete holds the conversation. The page reads the
 * rows again either way; an emptied conversation is titled again at its next
 * first message.
 */
export async function takeBackLast(id, { clientTurnId, fromRowId } = {}) {
  const record = ensureRecord(id);
  if (
    record.live ||
    record.queue.length > 0 ||
    record.retractGate ||
    record.deleteGate ||
    !clientTurnId
  ) {
    return null;
  }
  let openGate;
  record.retractGate = {
    promise: new Promise((resolve) => {
      openGate = resolve;
    }),
  };
  record.takingBack = { fromRowId };
  publish(record.id);
  let removed = false;
  let refused = null;
  let failed = false;
  try {
    const res = await request(
      `${API_BASE_URL}/conversations/${record.id}/turns/${clientTurnId}/retract`,
      { method: "POST" }
    );
    if (res.ok) {
      const body = await res.json().catch(() => ({}));
      removed = body?.removed === true;
      if (body?.title_reset) {
        titleAgain(record);
      }
    } else {
      const reason = await refusalReason(res);
      if (TAKE_BACK_REFUSALS.includes(reason)) {
        // The user's gesture answered: the backend's own INFO record says it.
        refused = reason;
        log.info(`Taking back the last exchange of conversation ${record.id} refused: ${reason}`);
      } else {
        failed = true;
        log.warn(
          `Taking back the last exchange of conversation ${record.id} failed (HTTP ${res.status})`
        );
      }
    }
  } catch (error) {
    failed = true;
    log.warn(`Taking back the last exchange of conversation ${record.id} failed`, error);
  }
  record.takingBack = null;
  record.retractGate = null;
  openGate();
  record.endedSeq += 1;
  publish(record.id);
  return { removed, refused, failed };
}

// The queue of `record` empties: a regenerate waiting its turn is cancelled
// (its question is a stored row with markers, not something the composer
// could resend), every other message is returned in order, unsent.
function takeQueue(record) {
  const taken = record.queue.filter((item) => !item.regenerate);
  record.queue.forEach((item) => {
    item.cancelled = true;
  });
  record.queue = [];
  publish(record.id);
  return taken;
}

/**
 * Hands `items` (`{question, images, imagePaths, attachments}`) back to the
 * composer of conversation `id`, in order, above what is typed.
 */
export function restoreToComposer(id, items) {
  queueRestore(records.get(String(id))?.composerKey ?? String(id), composerContentOf(items));
}

// Messages that left the queue come back into their conversation's composer
// (now, or when one mounts), after `lead` (a message given back with them),
// in order, above what is typed: those the backend deleted from its queue,
// and those it never held (`decideOne`). They post nothing. They come back
// together, once every one is decided, and after what this conversation gave
// back before.
function handBack(record, items, lead = []) {
  const decisions = items.map((item) => decideOne(record, item));
  const contentsOf = (outcomes) => [
    ...lead,
    ...items.filter((item, i) => comesBack(outcomes[i])).map(composerItemOf),
  ];
  if (!record.handBacks && decisions.every((decision) => decision === "back")) {
    const back = contentsOf(decisions);
    if (back.length > 0) {
      queueRestore(record.composerKey, composerContentOf(back));
    }
    return;
  }
  chainHandBack(record, decisions, contentsOf);
}

/**
 * Stop with messages waiting: this conversation's queued messages leave the
 * queue and come back into its composer, in order, above what is typed
 * (`queueRestore`). They post nothing, and their mirror rows are deleted. A
 * regenerate waiting its turn is cancelled, never returned. Another
 * conversation's queue is never touched. Returns how many messages left.
 */
export function returnQueued(id) {
  const record = records.get(String(id));
  if (!record || record.queue.length === 0) {
    return 0;
  }
  const count = record.queue.length;
  handBack(record, takeQueue(record));
  return count;
}

/**
 * This conversation's messages waiting their turn leave the queue and go
 * nowhere (the caller holds them): the Arena taking a prompt back from every
 * side.
 */
export function discardQueued(id) {
  const record = records.get(String(id));
  if (record && record.queue.length > 0) {
    takeQueue(record).forEach(forgetMirror);
  }
}

/**
 * A click on a queued message: that message alone leaves the queue (its
 * mirror row deleted) and comes back into the composer as `returnQueued`
 * returns one. False when `turnId` names no message queued in this
 * conversation (it has been sent meanwhile), or a regenerate or an edit
 * waiting its turn.
 */
export function returnQueuedItem(id, turnId) {
  const record = records.get(String(id));
  const item = record?.queue.find((queued) => queued.turnId === turnId);
  if (!item || isRewrite(item)) {
    return false;
  }
  record.queue = record.queue.filter((queued) => queued !== item);
  publish(record.id);
  handBack(record, [item]);
  return true;
}

/**
 * One message leaves this conversation's queue, and the caller gives it back:
 * a prompt of the Arena, queued on several sides, comes back once. Resolves
 * whether it comes back (false once it slipped into an answer, or when
 * `turnId` names no message queued here).
 */
export async function withdrawQueued(id, turnId) {
  const record = records.get(String(id));
  const item = record?.queue.find((queued) => queued.turnId === turnId);
  if (!item) {
    return false;
  }
  record.queue = record.queue.filter((queued) => queued !== item);
  publish(record.id);
  return comesBack(await decideOne(record, item));
}

/**
 * Arrow Up in an empty composer: the LAST message queued in this
 * conversation leaves the queue, as `returnQueuedItem`. False when none is
 * queued — a sent message is never taken, nor is a waiting regenerate.
 */
export function returnLastQueued(id) {
  const record = records.get(String(id));
  const last = record?.queue.filter((queued) => !isRewrite(queued)).at(-1);
  return last ? returnQueuedItem(id, last.turnId) : false;
}

/**
 * Reads the conversation's rows in the backend's queue (`GET
 * .../{id}/queue`) and adopts each one this window does not know: it was left
 * there (a settle that failed for this conversation, a page that went before
 * it could send it). An adopted message is queued here like one the user sent
 * now, after the messages already queued, shown as waiting, and sent in its
 * turn naming its row (`queue_id`); it is never written to the backend again,
 * and its images are read back from their files. Called when the
 * conversation opens and at the start of each of its turns; a row is adopted
 * once, and a row this window named is never adopted (it is queued here,
 * sent, or being deleted). `baselineRowId` is the newest row the page knew.
 * Resolves with the number of messages adopted.
 */
export async function reconcileQueue(id, { baselineRowId = null } = {}) {
  // A conversation deleted or left (dropped) has no queue to read, and its
  // record is never made again.
  if (droppedConversations.has(String(id))) {
    return 0;
  }
  const record = ensureRecord(id);
  // The previous page's settle puts its rows back as messages: they are no
  // queue to adopt. A backend restarting answers nothing.
  const settling = whenQueueSettled();
  if (settling) {
    await settling;
  }
  while (backendGate) {
    await backendGate.promise;
  }
  if (record.dropped || record.deleteGate || records.get(record.id) !== record) {
    return 0;
  }
  let rows;
  try {
    const res = await request(`${API_BASE_URL}/conversations/${record.id}/queue`);
    if (!res.ok) {
      // A conversation that does not exist (any more) has no queue.
      if (res.status !== 404) {
        log.warn(`Could not read the queue of conversation ${record.id} (HTTP ${res.status})`);
      }
      return 0;
    }
    rows = await res.json();
  } catch (error) {
    log.warn(`Could not read the queue of conversation ${record.id}`, error);
    return 0;
  }
  if (!Array.isArray(rows) || record.dropped || records.get(record.id) !== record) {
    return 0;
  }
  const orphans = rows.filter(
    (row) => typeof row?.queue_id === "string" && !knownQueueIds.has(row.queue_id)
  );
  // Claimed before anything is awaited: a second read in flight adopts none.
  orphans.forEach((row) => knownQueueIds.add(row.queue_id));
  for (const row of orphans) {
    await adoptQueueRow(record, row, baselineRowId);
  }
  return orphans.length;
}

async function adoptQueueRow(record, row, baselineRowId) {
  const content = await readMessageRecord({
    attachments: {
      question: typeof row.question === "string" ? row.question : "",
      image_paths: row.image_paths,
      attachments: row.attachments,
    },
  });
  if (record.dropped || records.get(record.id) !== record) {
    return;
  }
  log.info(`Queued message ${row.queue_id} of conversation ${record.id} adopted from the backend`);
  const item = {
    turnId: newTurnId(),
    queueId: row.queue_id,
    question: content.question,
    images: content.images,
    imagePaths: content.imagePaths,
    attachmentPaths: content.attachments,
    baselineRowId,
    cancelled: false,
    // Its row exists: nothing to write.
    mirror: Promise.resolve(),
    persisted: true,
    // Never sent before the window knows whether a card waits here.
    adopted: true,
  };
  record.queue.push(item);
  publish(record.id);
  dispatch(record, item);
}

/**
 * A DELETE is about to go out for this conversation: its live answer and its
 * title are aborted (the backend deletes only once both have ended, and the
 * abort ends them now), and its queued messages hold — they are dropped only once the
 * delete succeeded (`dropConversation`), so a failed delete loses nothing.
 */
export function beginConversationDelete(id) {
  const record = records.get(String(id));
  if (!record) {
    return;
  }
  if (!record.deleteGate) {
    let open;
    const promise = new Promise((resolve) => {
      open = resolve;
    });
    record.deleteGate = { promise, open };
  }
  record.live?.controller.abort();
  record.titleAbort?.abort();
}

/** The DELETE failed: the queue runs again, nothing was lost. */
export function conversationDeleteFailed(id) {
  const record = records.get(String(id));
  if (record?.deleteGate) {
    record.deleteGate.open();
    record.deleteGate = null;
  }
}

/**
 * The conversation is gone (deleted from the history row, or an ephemeral one
 * left, #428): its answer is aborted — the user asked for it, so the abort is
 * neither an error nor a red bubble — and its queue is dropped.
 */
export function dropConversation(id) {
  droppedConversations.add(String(id));
  const record = records.get(String(id));
  if (!record) {
    return;
  }
  record.dropped = true;
  // A deleted conversation's rows went with it; the delete is idempotent.
  record.queue.forEach(withdraw);
  record.queue = [];
  record.live?.controller.abort();
  record.titleAbort?.abort();
  // A dispatch parked on the delete gate wakes up, sees the drop and
  // releases the slot.
  record.deleteGate?.open();
  record.deleteGate = null;
  if (record.resumeItem) {
    record.resumeItem.cancelled = true;
  }
  openApprovalHold(record);
  records.delete(record.id);
  publish(record.id);
}

/**
 * The backend is about to restart while the window stays open (the
 * inference-engine switch, `useEngineSwitch`): the queue holds — nothing is
 * sent, and the answer the restart cuts does not give the queued messages
 * back — until `resumeAfterBackendRestart`, when the new backend is ready
 * (App.jsx) or the restart did not happen. The backend ends the answer being
 * written itself, saved like a Stop's, before it stops (#817); one whose
 * stream the restart still cuts after its question was written stays as
 * interrupted, never red.
 */
export function holdForBackendRestart() {
  if (!backendGate) {
    let open;
    const promise = new Promise((resolve) => {
      open = resolve;
    });
    backendGate = { promise, open };
  }
}

/** The backend is back (or never went): the queue goes on, in order. */
export function resumeAfterBackendRestart() {
  if (backendGate) {
    backendGate.open();
    backendGate = null;
  }
  // The mirror rows a DELETE could not reach (the backend was down) go now.
  retryPendingDeletes();
  // The answers the restart cut are checked against what the backend saved.
  const cuts = [...restartCuts];
  restartCuts.clear();
  cuts.forEach(([id, cut]) => verifyRestartCut(id, cut));
}

// An answer a backend restart cut after its question was written is kept as
// interrupted only when the new backend holds its answer row (#817: the
// stopping backend saves it). Without one — the backend was killed before it
// could, or its rows cannot be read — it shows the lost connection after all,
// as it would have without the restart.
async function verifyRestartCut(id, { turnId, error }) {
  let saved = false;
  try {
    const res = await request(`${API_BASE_URL}/conversations/${id}/fetch_messages`);
    const rows = res.ok ? await res.json() : [];
    const questionId = records.get(id)?.settled?.userMessageId;
    const at = Array.isArray(rows) ? rows.findIndex((row) => row.id === questionId) : -1;
    saved = at >= 0 && rows[at + 1] !== undefined && rows[at + 1].sender !== "user";
  } catch (readError) {
    log.warn(`Could not read conversation ${id} once the backend was back`, readError);
  }
  const record = records.get(id);
  if (saved || !record || record.dropped || record.settled?.turnId !== turnId) {
    return;
  }
  log.error("Streaming error during response generation", error);
  const { assistant } = record.settled;
  record.settled = {
    ...record.settled,
    assistant: {
      ...assistant,
      content: joinFailure(
        assistant.content,
        `${ERROR_SENTINEL} ${i18n.t("chat:errors.connectionInterrupted")}`
      ),
      trace: assistant.trace ? errorTurnTrace(assistant.trace) : assistant.trace,
    },
  };
  if (record.unseen === "done") {
    record.unseen = "error";
  }
  publish(id);
}

/** Whether the queue holds for a backend restart. */
export function isQueueHeldForBackendRestart() {
  return backendGate !== null;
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

// A turn that ended while the window was hidden or unfocused marked its
// conversation unseen even though its page is the one shown: the answer is
// seen the moment the window comes back to it.
if (typeof window !== "undefined") {
  const clearUnseenOnReturn = () => {
    if (typeof document !== "undefined" && document.hidden) {
      return;
    }
    const record = viewing ? records.get(viewing) : null;
    if (record && record.unseen) {
      record.unseen = null;
      publish(record.id);
    }
  };
  window.addEventListener("focus", clearUnseenOnReturn);
  if (typeof document !== "undefined") {
    document.addEventListener("visibilitychange", clearUnseenOnReturn);
  }
}

/** The conversation the page shows now (a string id), null between pages. */
export function viewedConversation() {
  return viewing;
}

/**
 * Hears every answer that ended on its own — answered, failed, or paused on a
 * card that waits for the user ("approval"), never one the user stopped or
 * took back, one refused before it ran or lost before its question was
 * written, nor one of a conversation deleted or left: `{id, outcome:
 * "answered"|"failed"|"approval", content, queued, titleDraft}`, `queued` the messages
 * still waiting in that conversation. Called after the statuses changed.
 * `scope` is whose answers: the conversations' ("chat"), or the sides of the
 * Arena ("arena", with the prompt's `ticket` and `lost`, whether its question
 * was never written). Returns the unsubscribe function.
 */
export function onTurnEnded(listener, { scope = "chat" } = {}) {
  endListeners.set(listener, scope);
  return () => endListeners.delete(listener);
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
    record.deleteGate?.open();
    record.deleteGate = null;
    if (record.resumeItem) {
      record.resumeItem.cancelled = true;
    }
    record.approvalHold?.open();
    record.approvalHold = null;
  }
  records.clear();
  snapshots.clear();
  endListeners.clear();
  statusesCache = new Map();
  viewing = null;
  engineVersionCounter = 0;
  queueNoticeSeq = 0;
  pendingDeletes.clear();
  knownQueueIds.clear();
  droppedConversations.clear();
  storeGeneration += 1;
  clearTimeout(replayTimer);
  replayTimer = null;
  replayAttempt = 0;
  replayAgain = false;
  retryingDeletes = null;
  deleteTimeout = DELETE_TIMEOUT_MS;
  replayGiveUp = REPLAY_GIVE_UP_MS;
  restartCuts.clear();
  approvalChanges = 0;
  backendGate?.open();
  backendGate = null;
  injectedFetcher = null;
  resetEngineSlot();
  notify();
}
