// What an assistant turn's trace holds, sorted by where it renders.
//
// The trace (live while streaming, persisted with the message) carries the
// reasoning strip's events -- thinking / tool_call / tool_result, plus a
// leading {"t":"truncated"} marker on a capped replay -- and the compaction
// markers (#614): one {"t":"compaction","phase":"done",...} per compaction the
// turn ran, rendered as separators above the bubble, never inside the strip.
// A /compact run (#585) saves its own `done` event, `manual: true`, on the
// last answer it found: that separator renders below the bubble.
// A failed turn also holds {"t":"error_detail","text","request_id"} (#615): the
// cleaned cause, shown under the red headline. A curated turn holds
// {"t":"curated_error","kind","params"} (#690): what its sentence is
// translated from (utils/curatedTurns.js). The notes that open an answer (an
// image or an attachment the model did not get in full) each hold
// {"t":"notice","kind","params","text"} (#764), what they are translated from
// (utils/answerNotices.js). A turn whose MCP servers were not all connected
// holds {"t":"mcp_unavailable","servers"} (#543), one quiet line above the answer.
// A turn that asked for the user's approval holds
// {"t":"approval_request","approval_id","mode","calls"} and, once answered,
// {"t":"approval_decision","approval_id","decision","by","scope","reason"};
// a tool call that ran or was refused without a card carries
// `permission` ("never_ask", "auto" or "refused_by_rule"). They render in the
// answer, in trace order (components/permissions/PermissionEvents.jsx).

const STRIP_KINDS = new Set(["thinking", "tool_call", "tool_result"]);

const isEvent = (e) => !!e && typeof e === "object";

export const isCompactionDone = (e) => isEvent(e) && e.t === "compaction" && e.phase === "done";

/** Whether the trace holds anything the reasoning strip renders. */
export function hasStripEvents(trace) {
  return Array.isArray(trace) && trace.some((e) => isEvent(e) && STRIP_KINDS.has(e.t));
}

const compactionMarkers = (trace) => (Array.isArray(trace) ? trace.filter(isCompactionDone) : []);

/** The compactions the turn ran before its answer, in order (above the bubble). */
export function automaticCompactions(trace) {
  return compactionMarkers(trace).filter((e) => e.manual !== true);
}

/** The /compact runs saved on this answer, in order (below the bubble). */
export function manualCompactions(trace) {
  return compactionMarkers(trace).filter((e) => e.manual === true);
}

const isErrorDetail = (e) =>
  isEvent(e) && e.t === "error_detail" && typeof e.text === "string" && e.text !== "";

/** The cleaned cause of an unexpectedly failed turn (#615):
 * {"t":"error_detail","text","request_id"}, or null. */
export function errorDetailOf(trace) {
  return (Array.isArray(trace) && trace.find(isErrorDetail)) || null;
}

const isCuratedError = (e) => isEvent(e) && e.t === "curated_error";

/** The curated kind of a turn (#690):
 * {"t":"curated_error","kind","params","text"}, or null. */
export function curatedErrorOf(trace) {
  return (
    (Array.isArray(trace) && trace.find((e) => isCuratedError(e) && typeof e.kind === "string")) ||
    null
  );
}

const isNotice = (e) => isEvent(e) && e.t === "notice" && typeof e.kind === "string";

/** The notes that open an answer (#764), in order:
 * {"t":"notice","kind","params","text"} each. */
export function answerNoticesOf(trace) {
  return Array.isArray(trace) ? trace.filter(isNotice) : [];
}

const isApprovalRequest = (e) =>
  isEvent(e) && e.t === "approval_request" && typeof e.approval_id === "string";
const isApprovalDecision = (e) =>
  isEvent(e) && e.t === "approval_decision" && typeof e.approval_id === "string";

// What a tool call's `permission` says when it ran or was refused without a
// card; any other value (or none) is a call the default rules let through.
const TOOL_PERMISSION_NOTES = Object.freeze(["never_ask", "auto", "refused_by_rule"]);

/** The permission events of a trace, in order: a note per tool call that ran
 * or was refused without a card (`{kind: "note", permission, event}`), and
 * each request for the user's approval with its decision, null while none
 * came (`{kind: "approval", request, decision}`). */
export function permissionItemsOf(trace) {
  if (!Array.isArray(trace)) {
    return [];
  }
  const items = [];
  const byId = new Map();
  for (const e of trace) {
    if (isEvent(e) && e.t === "tool_call" && TOOL_PERMISSION_NOTES.includes(e.permission)) {
      items.push({ kind: "note", permission: e.permission, event: e });
    } else if (isApprovalRequest(e)) {
      const item = { kind: "approval", request: e, decision: null };
      byId.set(e.approval_id, item);
      items.push(item);
    } else if (isApprovalDecision(e) && byId.has(e.approval_id)) {
      byId.get(e.approval_id).decision = e;
    }
  }
  return items;
}

/** The names of the MCP servers the answer went without (#543):
 * {"t":"mcp_unavailable","servers":[{"server","state"}]}. */
export function serversMissedBy(trace) {
  const missed = Array.isArray(trace)
    ? trace.filter((e) => isEvent(e) && e.t === "mcp_unavailable" && Array.isArray(e.servers))
    : [];
  return [...new Set(missed.flatMap((e) => e.servers.map(({ server }) => server)))];
}

/** The last request of the trace no decision answers yet, or null. */
export function openApprovalRequest(trace) {
  const open = permissionItemsOf(trace).filter(
    (item) => item.kind === "approval" && item.decision === null
  );
  return open.length > 0 ? open[open.length - 1].request : null;
}

/** Whether the trace holds the decision of the request `approvalId`. */
export function hasApprovalDecision(trace, approvalId) {
  return (
    Array.isArray(trace) && trace.some((e) => isApprovalDecision(e) && e.approval_id === approvalId)
  );
}

/** What an error turn keeps of its trace: its compactions (checkpointed before
 * the model call failed), the cause of its failure, the kind of a curated
 * one and its notices, its permission requests and decisions, or nothing. */
export function errorTurnTrace(trace) {
  if (!Array.isArray(trace)) {
    return null;
  }
  const kept = trace.filter(
    (e) =>
      isCompactionDone(e) ||
      isErrorDetail(e) ||
      isCuratedError(e) ||
      isNotice(e) ||
      isApprovalRequest(e) ||
      isApprovalDecision(e)
  );
  return kept.length > 0 ? kept : null;
}
