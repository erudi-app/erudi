// The rows a conversation's thread shows, from the fetched DB rows and the
// turn store's snapshot (shared/turns/turnStore.js): pure functions, used by
// useConversationThread.
import { getDisplayContent } from "../../utils/messageContent";
import { hasApprovalDecision } from "../../utils/traceEvents";

// Whether a fetched DB row matches a bubble the turn store still holds
// (#303): by persisted id when the backend sent one (the `turn` and `done`
// events), by content otherwise — the raw text, or the readable text with the
// internal attachment markers stripped (a stored user row carries them, the
// optimistic bubble does not).
export const rowMatches = (row, sender, content, messageId) => {
  if (messageId !== null && messageId !== undefined) {
    return row.id === messageId;
  }
  if (row.sender !== sender) {
    return false;
  }
  const stored = (row.content || "").trim();
  const local = (content || "").trim();
  return stored === local || getDisplayContent(stored).trim() === local;
};

// Only a row persisted AFTER the turn was sent may cover its bubbles: each
// turn carries the highest row id its sender saw (`baselineRowId`), so an old
// row with the same text (a re-sent "continue", a second image-only message)
// never hides the new bubble and never releases a settled turn. Without a
// baseline (none was known at send time) any row may cover, as before.
export const isNewRow = (row, baselineRowId) =>
  baselineRowId === null ||
  baselineRowId === undefined ||
  (typeof row.id === "number" && row.id > baselineRowId);

// A row covers at most ONE tail bubble: claimed rows are spent. Returns the
// covering row, or null.
const claimCoveringRow = (rows, used, baselineRowId, sender, content, messageId) => {
  for (const row of rows) {
    if (used.has(row.id) || !isNewRow(row, baselineRowId)) {
      continue;
    }
    if (rowMatches(row, sender, content, messageId)) {
      used.add(row.id);
      return row;
    }
  }
  return null;
};

// A settled assistant with nothing to show: a turn aborted before the model
// wrote a word. Its bubble is never rendered — the persisted row (the
// interrupted marker, B1) says what happened.
const settledAssistantEmpty = (settled) =>
  !settled.assistant.content && !settled.assistant.trace?.length;

// What covers a settled turn's ASSISTANT. A completed turn (`done`) matches
// by id, then by content. A turn that ended without `done` (stopped, lost
// connection) never matches by content — the backend persisted something
// else: the tokens in flight, or the notes and the interrupted marker — so
// the DB is authoritative: the first assistant row after the turn's own user
// row covers it.
const claimSettledAssistantRow = (rows, used, settled, userRow) => {
  if (settled.completed) {
    return claimCoveringRow(
      rows,
      used,
      settled.baselineRowId,
      "llm",
      settled.assistant.content,
      settled.assistantMessageId
    );
  }
  const floor = typeof userRow?.id === "number" ? userRow.id : settled.baselineRowId;
  for (const row of rows) {
    if (used.has(row.id) || row.sender !== "llm" || !isNewRow(row, floor)) {
      continue;
    }
    used.add(row.id);
    return row;
  }
  return null;
};

// A card's answer continues the answer that paused on the card (the same
// row): a refetch covers it once that row holds the card's decision.
const resumeCoveredBy = (rows, resume) =>
  rows.some(
    (row) =>
      row.id === resume.assistantMessageId && hasApprovalDecision(row.trace, resume.approvalId)
  );

// The bubble of a card's answer, in place of the paused row: that row's trace
// up to the card, then what the answer streamed.
const resumedBubble = (turn, streaming) => ({
  id: `turn-${turn.turnId}-assistant`,
  sender: "llm",
  content: turn.assistant.content,
  trace: [...turn.resume.priorTrace, ...(turn.assistant.trace ?? [])],
  streaming,
  reloading: streaming ? turn.assistant.reloading : undefined,
  compacting: streaming ? turn.assistant.compacting : undefined,
  local: true,
});

// The paused row a card's answer stands in for, hidden while the store shows
// it (live, or settled and not covered by a refetch yet), or null.
export const resumedRowIdOf = (snapshot, rows) => {
  if (snapshot.live?.resume) {
    return snapshot.live.resume.assistantMessageId;
  }
  const resume = snapshot.settled?.resume;
  return resume && !resumeCoveredBy(rows, resume) ? resume.assistantMessageId : null;
};

// Whether a refetch covers the settled turn (what releases it): its user row
// first, then its assistant row by the rule above.
export const settledCoveredBy = (rows, settled) => {
  if (settled.resume) {
    return resumeCoveredBy(rows, settled.resume);
  }
  const used = new Set();
  const userRow = claimCoveringRow(
    rows,
    used,
    settled.baselineRowId,
    "user",
    settled.user.content,
    settled.userMessageId
  );
  return Boolean(userRow && claimSettledAssistantRow(rows, used, settled, userRow));
};

// The thread the page renders is the fetched DB rows PLUS the turn store's
// tail: the settled turn a refetch does not cover yet (its DB insert raced,
// #303), the live turn's bubbles, then the queued messages. A blind list
// replacement here once erased streamed answers; now the store owns them and
// the fetched rows only ever cover them away.
export const turnTail = (snapshot, fetched) => {
  const tail = [];
  const used = new Set();
  const userBubble = (turnId, user) => ({
    id: `turn-${turnId}-user`,
    sender: "user",
    content: user.content,
    images: user.images,
    attachmentNames: user.attachmentNames,
    // The turn's name: a compaction of this turn names it as the first
    // message it kept (`keptFromSeparator`).
    clientTurnId: turnId,
    local: true,
  });
  // The queued messages that slipped into a turn's answer (`user_injected`):
  // between its question and its answer, each until a fetched row covers it
  // (by its row id), its notices in its trace as the stored row carries them.
  const pushInjected = (turn) => {
    for (const injected of turn.injected ?? []) {
      if (
        claimCoveringRow(
          fetched,
          used,
          turn.baselineRowId,
          "user",
          injected.user.content,
          injected.userMessageId
        )
      ) {
        continue;
      }
      tail.push({
        ...userBubble(turn.turnId, injected.user),
        id: `turn-${turn.turnId}-injected-${injected.userMessageId}`,
        clientTurnId: injected.queueId,
        trace: injected.notices.map((notice) => ({ t: "notice", ...notice })),
      });
    }
  };
  const { settled, live, queue, retracting } = snapshot;
  if (settled?.resume) {
    if (!resumeCoveredBy(fetched, settled.resume) && !settledAssistantEmpty(settled)) {
      tail.push(resumedBubble(settled, false));
    }
  } else if (settled) {
    const userRow = claimCoveringRow(
      fetched,
      used,
      settled.baselineRowId,
      "user",
      settled.user.content,
      settled.userMessageId
    );
    if (!userRow) {
      tail.push(userBubble(settled.turnId, settled.user));
    }
    pushInjected(settled);
    const assistantRow = claimSettledAssistantRow(fetched, used, settled, userRow);
    if (!assistantRow && !settledAssistantEmpty(settled)) {
      tail.push({
        id: `turn-${settled.turnId}-assistant`,
        sender: "llm",
        content: settled.assistant.content,
        trace: settled.assistant.trace,
        streaming: false,
        local: true,
      });
    }
  }
  if (live?.resume) {
    tail.push(resumedBubble(live, true));
  } else if (live) {
    if (
      !claimCoveringRow(
        fetched,
        used,
        live.baselineRowId,
        "user",
        live.user.content,
        live.userMessageId
      )
    ) {
      tail.push(userBubble(live.turnId, live.user));
    }
    pushInjected(live);
    tail.push({
      id: `turn-${live.turnId}-assistant`,
      sender: "llm",
      content: live.assistant.content,
      trace: live.assistant.trace,
      streaming: true,
      reloading: live.assistant.reloading,
      compacting: live.assistant.compacting,
      local: true,
    });
  }
  // Below the live answer, so they move down as it grows; each keeps its id
  // when it becomes the live turn, and settles in place.
  for (const queued of queue) {
    // An edit or a regenerate waiting its turn shows nothing yet: the old
    // exchange stays as it is until the engine is free (its own pending line
    // says it waits).
    if (queued.regenerate || queued.edit) {
      continue;
    }
    tail.push({
      ...userBubble(queued.turnId, queued.user),
      queuedTurnId: queued.turnId,
      queueId: queued.queueId,
    });
  }
  // The message being taken back stays, dimmed, until the backend answers.
  if (retracting) {
    tail.push({ ...userBubble(retracting.turnId, retracting.user), retracting: true });
  }
  return tail;
};

// The rows a regenerate replaces are out of the thread while it runs and
// until a refetch covers it (the store's `hidden` range).
export const withoutReplacedRows = (rows, hidden) =>
  hidden
    ? rows.filter(
        (row) =>
          !(typeof row.id === "number" && row.id >= hidden.fromRowId && row.id <= hidden.toRowId)
      )
    : rows;

// The paused row a card's answer stands in for leaves the thread meanwhile.
export const withoutResumedRow = (rows, rowId) =>
  rowId === null || rowId === undefined ? rows : rows.filter((row) => row.id !== rowId);
