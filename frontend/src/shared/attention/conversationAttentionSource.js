// The conversations as a source of answers for the system notifications and
// the OS badges (attentionBridge.js describes a source). The turn store says
// what ended and which conversations wait to be seen (`done-unseen`,
// `error-unseen`, the sidebar's badges); this adds what a notification shows:
// the conversation's title, read from memory (no request), and the beginning
// of the answer.
import i18n from "../../i18n";
import { answerExcerpt } from "../../utils/answerExcerpt";
import { conversationPath } from "../../utils/routes";
import { conversationName } from "../conversationTitles";
import { getStatuses, onTurnEnded, subscribe, viewedConversation } from "../turns/turnStore";

const UNSEEN_STATUSES = new Set(["done-unseen", "error-unseen"]);
// A turn of the conversation is on its way: its end will say what to announce.
const LIVE_STATUSES = new Set(["waiting", "loading-model", "streaming"]);
// The name the backend stores for a conversation with no title.
const DEFAULT_CONVERSATION_NAME = "New Conversation";

// The title as the sidebar shows it: the name the history list holds, else
// the title written this session, else the translated "New Conversation".
function conversationTitle({ id, titleDraft }) {
  const name = conversationName(id);
  if (name && name !== DEFAULT_CONVERSATION_NAME) {
    return name;
  }
  return titleDraft || i18n.t("chat:conversation.untitled");
}

export function createConversationAttentionSource() {
  // The store notifies on every token flush, but its statuses Map changes
  // identity only when a status does: the list is recomputed only then.
  let statusesSeen = null;
  let unseen = [];
  return {
    source: "conversation",
    subscribe,
    unseenKeys: () => {
      const statuses = getStatuses();
      if (statuses !== statusesSeen) {
        statusesSeen = statuses;
        unseen = [...statuses]
          .filter(([, entry]) => UNSEEN_STATUSES.has(entry.status))
          .map(([id]) => id);
      }
      return unseen;
    },
    isDisplayed: (key) => viewedConversation() === key,
    pathFor: (key) => conversationPath(key),
    onAnswerEnded: (listener) => {
      const announce = (event) =>
        listener({
          key: event.id,
          title: conversationTitle(event),
          // A failure is announced as one, never with its error text, and a
          // card waiting for the user says so, with no excerpt.
          excerpt: event.outcome === "answered" ? answerExcerpt(event.content) : null,
          outcome: event.outcome,
        });
      // The answers withheld while their conversation's queue goes on, by id:
      // one notification when the queue drains, for its last answer.
      const withheld = new Map();
      const stopEnds = onTurnEnded((event) => {
        withheld.delete(event.id);
        // An answer paused on a permission card waits for the user now,
        // whatever is queued behind it (the queue holds until it is answered).
        if (event.outcome === "approval") {
          announce(event);
          return;
        }
        if (event.queued > 0) {
          withheld.set(event.id, event);
          return;
        }
        announce(event);
      });
      // A queue can also empty with no turn ending after the withheld answer
      // (handed back to the composer by a failure elsewhere, its last message
      // no longer queued): the answer is announced then, if still unseen.
      const stopChanges = subscribe(() => {
        if (withheld.size === 0) {
          return;
        }
        const statuses = getStatuses();
        for (const [id, event] of withheld) {
          const entry = statuses.get(id);
          if (entry && (entry.queued > 0 || LIVE_STATUSES.has(entry.status))) {
            continue;
          }
          withheld.delete(id);
          if (entry && UNSEEN_STATUSES.has(entry.status)) {
            announce(event);
          }
        }
      });
      return () => {
        stopEnds();
        stopChanges();
      };
    },
  };
}
