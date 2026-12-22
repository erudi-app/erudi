// What a conversation's messages offer (1.5.0), read from the rows the page
// fetched (docs/guides/conversations.md, "Edit, regenerate and take back"):
//
// - "Edit this message" on every message of the user;
// - "Regenerate the answer" on every answer, and on a message of the user
//   that has no answer of its own;
// - the take-back ("Delete") on the last exchange: the last answer goes and
//   its message comes back in the composer;
//
// none of them in the summarized part, which the backend marks on every row
// (`summarized`, the rule its refusals apply: an answer takes its message's
// value), and the take-back not when the last message of the user is there.
// An edit and a take-back name the message by its turn (`client_turn_id`):
// a row without one (stored before 1.4.0) offers neither. A regenerate names
// the row: the backend aligns one without a turn name by its text, as the
// conversation's last message only, so such a message regenerates only while
// no other message of the user follows it (elsewhere the backend would
// answer `history_unclear`).
//
// The page applies the conversation-wide gate (an answer being written,
// messages waiting, a take-back or a /compact in flight) before reading these.

import { isCompactionDone } from "./traceEvents";

const isUser = (row) => row.sender === "user";
const isPersisted = (row) => typeof row.id === "number";
const turnNameOf = (row) => row.client_turn_id ?? row.clientTurnId ?? null;

const NO_GESTURE = Object.freeze({ edit: false, regenerate: null, takeBack: null });

/**
 * Whether a message of the user follows the message `sourceRowId` in `rows`:
 * what an edit of that message, or a regenerate of its answer, asks a
 * confirmation for (the messages that follow leave). Editing the last message
 * or regenerating the last answer asks nothing: only its answer follows.
 */
export function anotherMessageFollows(rows, sourceRowId) {
  const at = rows.findIndex((row) => row.id === sourceRowId);
  return at >= 0 && rows.slice(at + 1).some(isUser);
}

/**
 * The gestures each persisted row offers: a Map from row id to
 * `{edit, regenerate, takeBack}` — `edit` a boolean, `regenerate` the row id
 * of the message to answer again (or null), `takeBack` `{clientTurnId,
 * sourceRowId, answered}` of the last message (or null). Rows the turn store still
 * holds (no persisted id) offer nothing and are not keys.
 */
export function messageGestures(rows) {
  const persisted = rows.filter(isPersisted);
  const gestures = new Map();
  // Whether the message at `index` can be answered again (see above).
  const regenerable = (index) =>
    Boolean(turnNameOf(persisted[index])) || !persisted.slice(index + 1).some(isUser);
  let lastUser = null;
  let lastUserIndex = -1;
  persisted.forEach((row, i) => {
    if (row.summarized) {
      gestures.set(row.id, NO_GESTURE);
      if (isUser(row)) {
        lastUser = row;
        lastUserIndex = i;
      }
      return;
    }
    if (isUser(row)) {
      lastUser = row;
      lastUserIndex = i;
      const next = persisted[i + 1];
      gestures.set(row.id, {
        edit: Boolean(turnNameOf(row)),
        // A message with no answer of its own is answered from itself.
        regenerate: (!next || isUser(next)) && regenerable(i) ? row.id : null,
        takeBack: null,
      });
      return;
    }
    gestures.set(row.id, {
      edit: false,
      regenerate:
        lastUser && !lastUser.summarized && regenerable(lastUserIndex) ? lastUser.id : null,
      takeBack: null,
    });
  });
  // The take-back sits on the last row: the last answer, or the last message
  // itself when it has no answer. Only when that row's message is the last
  // message of the user, outside the summarized part, and named by its turn.
  // A bubble the store still holds after it (a turn not settled yet) is the
  // last exchange instead: no take-back on the stored rows meanwhile.
  const last = rows.at(-1);
  if (last && isPersisted(last) && lastUser && !lastUser.summarized && turnNameOf(lastUser)) {
    gestures.set(last.id, {
      ...gestures.get(last.id),
      takeBack: {
        clientTurnId: turnNameOf(lastUser),
        sourceRowId: lastUser.id,
        // Whether an answer goes with the message (what the button says).
        answered: last !== lastUser,
      },
    });
  }
  return gestures;
}

/**
 * Where the separator of the conversation's last compaction is drawn, when it
 * moves: `{event, aboveRowId, carrierRowId}` when that compaction (the last
 * `compaction` `done` event, in row order then trace order, whatever the
 * row) is an automatic one whose `kept_from` names a message of the user on
 * screen (by its turn name, a message the turn store still holds included):
 * the separator then sits above that message — the first one the compaction
 * kept — instead of on the row that carries it. Null otherwise: a /compact
 * run, a separator stored without `kept_from` (1.4.x, or moved by a
 * truncation), or one whose message is gone keep their usual place. Earlier
 * compactions always stay where they are.
 */
export function keptFromSeparator(rows) {
  let carrier = null;
  let event = null;
  for (const row of rows) {
    for (const item of Array.isArray(row.trace) ? row.trace : []) {
      if (isCompactionDone(item)) {
        carrier = row;
        event = item;
      }
    }
  }
  if (!event || event.manual === true || !event.kept_from) {
    return null;
  }
  const kept = rows.find((row) => isUser(row) && turnNameOf(row) === event.kept_from);
  return kept ? { event, aboveRowId: kept.id, carrierRowId: carrier.id } : null;
}
