// The pure reducer of a conversation turn's NDJSON event stream: every case
// the conversation page's reader handled, with no React and no fetch. The
// turn store feeds it one parsed event at a time (`apply`), reads the
// accumulated state (`view`), and closes it (`finalView`). The strings it
// writes into the answer content are translated at call time (docs/i18n.md
// rule 4): the language can change while a turn runs.
import i18n from "../../i18n";
import { ERROR_SENTINEL } from "../../utils/messageContent";
import { errorTurnTrace } from "../../utils/traceEvents";
import { createLogger } from "../../utils/logger";

const log = createLogger("ndjsonTurn");

// The reload reasons with their own copy (the page maps each to its key);
// any other reason reads as the memory brake's.
const RELOAD_REASONS = ["memory", "idle", "manual"];

// A query whose `client_turn_id` already names a turn of its conversation is
// refused before anything is written (`TURN_ID_REUSED` in
// backend/src/domains/conversations/services.py): this `refused` reason on
// the stream's `error` event, or a 409 whose detail says it (the store's
// `isReusedTurnRefusal`).
export const TURN_ID_REUSED = "turn_id_reused";

// A message refused before anything is written because the conversation is
// still busy: an approval card or an open step while earlier work still runs
// on it (backend/src/domains/conversations/services.py, the `refused` reason
// of the stream's `error` event).
const TURN_IN_PROGRESS = "turn_in_progress";

// The red line of a failed turn goes below whatever the model had already
// written, as the backend stores it (a paragraph of its own).
export const joinFailure = (partial, failure) => {
  // Exactly one blank line: a notice already ends with one.
  const head = partial.replace(/\n+$/, "");
  return head ? `${head}\n\n${failure}` : failure;
};

/**
 * One turn's accumulator. `apply(evt)` reduces a parsed stream event in O(1)
 * and says how to paint it: `{ flush: "coalesce" | "now", immediate, done }` —
 * plain answer and reasoning text are the high-rate events and coalesce
 * (#618), with an immediate paint for the first answer text of the turn (it
 * ends the live trace strip and the typing indicator); anything else changes
 * what the bubble shows besides text and flushes now; `done` ends the read.
 * `view()` copies the trace: the store reads it once per coalesced publish,
 * never per stream line.
 */
export function createTurnAccumulator({ conversationId } = {}) {
  let content = "";
  const trace = [];
  // Trace of the final bubble when an HTTP failure replaced the turn (the
  // page renders `trace: null` for that case, as it always has).
  let traceErased = false;
  // The model is being reloaded (`memory_reload`): why picks the copy.
  let reloading = false;
  // A compaction in the pending bubble (#614): "during" from its `start`,
  // "after" from its `done`. The model speaking (its first answer, thinking
  // or tool event), an error, or the end of the turn ends either.
  let compacting = false;
  let sawError = false;
  let sawDone = false;
  let sawMemoryWarning = false;
  // The first event that is not `memory_warning` or `turn` ends the typing
  // indicator and the first-reply hint: a memory warning is a statement
  // about the machine, and `turn` only says the user row was persisted —
  // neither is the model speaking.
  let firstEventSeen = false;
  let memoryWarning = null;
  let engineFailure = null;
  // The ids of the persisted rows (backend contract): from the `turn` event
  // once the user row exists, and from `done`. Null while the backend does
  // not send them — coverage then falls back to content matching.
  let userMessageId = null;
  let assistantMessageId = null;

  const apply = (evt) => {
    if (!evt || typeof evt !== "object") {
      return { flush: "now", immediate: false, done: false };
    }
    // The first answer text of the turn ends the live trace strip (it
    // collapses) and replaces the typing indicator: a state change the user
    // sees at once, whatever window thinking opened. Blank text is none yet.
    const startsAnswer = evt.t === "answer" && !content.trim() && !!evt.text?.trim();
    switch (evt.t) {
      case "turn":
        // The user row is persisted (backend contract): its id is what the
        // refetch coverage matches on.
        if (evt.user_message_id !== null && evt.user_message_id !== undefined) {
          userMessageId = evt.user_message_id;
        }
        break;
      case "memory_reload":
        // Why the model reloads picks the copy: "idle" (the idle delay
        // unloaded it), "manual" (the user did) or "memory" (the memory
        // brake did; also any other reason).
        reloading = RELOAD_REASONS.includes(evt.reason) ? evt.reason : "memory";
        break;
      case "compaction":
        // `start` is the transient state; `done` is the marker the trace
        // keeps (persisted, replayed on reload).
        if (evt.phase === "start") {
          reloading = false;
          compacting = "during";
        } else if (evt.phase === "done") {
          compacting = "after";
          trace.push(evt);
        }
        break;
      case "answer":
        reloading = false;
        compacting = false;
        content += evt.text || "";
        // An empty-answer line (#554) or a note opening the answer (#764):
        // its kind, what it is translated from at display, joins the trace
        // as persisted.
        if (evt.curated_error) {
          trace.push({ t: "curated_error", ...evt.curated_error });
        }
        if (evt.notice) {
          trace.push({ t: "notice", ...evt.notice });
        }
        break;
      case "answer_retracted": {
        // The text the model wrote before calling a tool was narration
        // (#297): it leaves the end of the answer and joins the reasoning at
        // this point of the trace, as the backend stores it. A text that is
        // not the end of the answer is left where it is (and logged): moving
        // anything else would corrupt the answer.
        const text = evt.text || "";
        if (text && content.endsWith(text)) {
          content = content.slice(0, content.length - text.length);
          trace.push({ t: "thinking", text });
        } else if (text) {
          log.warn(
            `Retracted narration of conversation ${conversationId} is not the end of its answer`
          );
        }
        break;
      }
      // A request for the user's approval (the turn pauses on it: `done`
      // follows) and the decision that answered one join the trace like the
      // strip's events: the card and its folded line render from it.
      case "thinking":
      case "tool_call":
      case "tool_result":
      case "mcp_unavailable":
      case "approval_request":
      case "approval_decision":
        reloading = false;
        compacting = false;
        trace.push(evt);
        break;
      case "error":
        // The wire error event replaces the old in-band sentinel; map it
        // back to the SAME red bubble the persisted sentinel produces
        // (getDisplayContent / bubbleClass detect the sentinel substring).
        // The backend error text is already sentinel-prefixed.
        sawError = true;
        reloading = false;
        compacting = false;
        // Refused before anything was written: the turn's id already names a
        // turn of this conversation (TURN_ID_REUSED in
        // backend/src/domains/conversations/services.py). The app's own
        // answer, not a defect (WARNING), said in the interface language.
        if (evt.refused === TURN_IN_PROGRESS) {
          log.info(`Message to conversation ${conversationId} refused: the conversation is busy`);
          content = joinFailure(
            content,
            `${ERROR_SENTINEL} ${i18n.t("chat:errors.turnInProgress")}`
          );
          break;
        }
        if (evt.refused === TURN_ID_REUSED) {
          log.warn(
            `Message to conversation ${conversationId} refused: its turn id was already used`
          );
          content = joinFailure(content, `${ERROR_SENTINEL} ${i18n.t("chat:errors.turnIdReused")}`);
          break;
        }
        // The backend has the traceback; this side records that the turn
        // failed, on which conversation, and the engine's reason. A curated
        // turn (a prompt that does not fit, a timeout, the loop limit) is
        // the app's own answer, not a defect: WARNING, so it does not badge
        // the bug counter. A generic one is ERROR.
        (evt.curated ? log.warn : log.error)(
          `Generation failed for conversation ${conversationId}`,
          { code: evt.code || null, raw: evt.raw || null }
        );
        // Text streamed before the failure stays above the red line.
        content = joinFailure(
          content,
          evt.text || `${ERROR_SENTINEL} ${i18n.t("chat:errors.generationFailed")}`
        );
        if (evt.detail) {
          trace.push({
            t: "error_detail",
            text: evt.detail,
            request_id: evt.request_id || null,
          });
        }
        // A curated turn's kind and numbers (#690): its sentence is shown in
        // the interface language, as after a reload.
        if (evt.curated_error) {
          trace.push({ t: "curated_error", ...evt.curated_error });
        }
        // The engine identified WHY it failed (a card the bundled CUDA build
        // cannot drive, a driver too old, VRAM exhaustion): the store raises
        // the dialog that offers the matching remedy. Untyped failures stay
        // a red bubble and nothing else, as they always have.
        if (evt.code) {
          engineFailure = { code: evt.code, raw: evt.raw };
        }
        break;
      case "memory_warning":
        // Statement about NOW (this machine, this load): conversation state
        // only — never appended to the answer text or the trace, so it
        // survives neither the copy path nor a reload.
        sawMemoryWarning = true;
        memoryWarning = {
          reason: evt.reason,
          // Conversation + loaded model: what the `bound` copy quotes.
          footprintBytes: evt.footprint_bytes,
        };
        break;
      case "done":
        sawDone = true;
        reloading = false;
        compacting = false;
        if (evt.user_message_id !== null && evt.user_message_id !== undefined) {
          userMessageId = evt.user_message_id;
        }
        if (evt.assistant_message_id !== null && evt.assistant_message_id !== undefined) {
          assistantMessageId = evt.assistant_message_id;
        }
        break;
      default:
        // Unknown event type: ignore for forward compatibility.
        break;
    }
    if (!firstEventSeen && evt.t !== "memory_warning" && evt.t !== "turn") {
      firstEventSeen = true;
    }
    // Plain answer text and reasoning text are the high-rate events (a
    // reasoning model streams thousands of thinking tokens); anything else
    // flushes now (and carries the text received so far with it).
    const coalesce = (evt.t === "answer" && !evt.curated_error) || evt.t === "thinking";
    return { flush: coalesce ? "coalesce" : "now", immediate: startsAnswer, done: sawDone };
  };

  // The connection dropped mid-stream (not an abort the user asked for):
  // the red line goes below whatever had streamed.
  const connectionLost = () => {
    sawError = true;
    reloading = false;
    compacting = false;
    content = joinFailure(
      content,
      `${ERROR_SENTINEL} ${i18n.t("chat:errors.connectionInterrupted")}`
    );
  };

  // The backend refused the turn (non-OK HTTP): the bubble is the generic
  // failure alone, with no trace (`null`), matching the stored error row.
  const httpFailure = () => {
    sawError = true;
    reloading = false;
    compacting = false;
    traceErased = true;
    content = `${ERROR_SENTINEL} ${i18n.t("chat:errors.generationFailed")}`;
  };

  // A 409 before anything was written: the turn's id already names a turn of
  // this conversation. Nothing was stored, not a defect.
  const refusedTurnReuse = () => {
    sawError = true;
    reloading = false;
    compacting = false;
    traceErased = true;
    content = `${ERROR_SENTINEL} ${i18n.t("chat:errors.turnIdReused")}`;
  };

  const view = () => ({
    content,
    trace: trace.slice(),
    reloading,
    compacting,
    sawError,
    sawDone,
    sawMemoryWarning,
    firstEventSeen,
    memoryWarning,
    engineFailure,
    userMessageId,
    assistantMessageId,
  });

  // Turn is over: the reload and compaction states end, and an error turn
  // keeps only the compactions and the failure's cause of its trace, to
  // match persisted history (the backend persists nothing else for error
  // turns).
  const finalView = () => ({
    ...view(),
    trace: traceErased ? null : sawError ? errorTurnTrace(trace) : trace.slice(),
    reloading: false,
    compacting: false,
  });

  return { apply, view, finalView, connectionLost, httpFailure, refusedTurnReuse };
}
