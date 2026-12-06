// The conversations as a source of answers for the system notifications and
// the OS badges (attentionBridge.js describes a source). The turn store says
// what ended and which conversations wait to be seen (`done-unseen`,
// `error-unseen`, the sidebar's badges); this adds what a notification shows:
// the conversation's title, and the beginning of the answer.
import i18n from "../../i18n";
import { apiClient } from "../../services/api/client";
import { answerExcerpt } from "../../utils/answerExcerpt";
import { createLogger } from "../../utils/logger";
import { conversationPath } from "../../utils/routes";
import { getStatuses, onTurnEnded, subscribe, viewedConversation } from "../turns/turnStore";

const log = createLogger("conversationAttention");

const UNSEEN_STATUSES = new Set(["done-unseen", "error-unseen"]);
// The name the backend stores for a conversation with no title.
const DEFAULT_CONVERSATION_NAME = "New Conversation";

// The title as the sidebar shows it: the stored name, else the title being
// written this session, else the translated "New Conversation". Read when the
// answer ends, so a rename or a title generated meanwhile is the one shown.
async function conversationTitle(client, { id, titleDraft }) {
  let name = null;
  try {
    const conversation = await client.get(`/conversations/${id}`, { silentFailure: true });
    name = typeof conversation?.name === "string" ? conversation.name : null;
  } catch (error) {
    // Degraded: the notification still shows, under the fallback title.
    log.warn(`Could not read the title of conversation ${id} for its notification`, error);
  }
  if (name && name !== DEFAULT_CONVERSATION_NAME) {
    return name;
  }
  return titleDraft || i18n.t("chat:conversation.untitled");
}

/** @param {{client?: {get: Function}}} [options] - the API client (a test seam) */
export function createConversationAttentionSource({ client = apiClient } = {}) {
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
    onAnswerEnded: (listener) =>
      onTurnEnded(async (event) => {
        // The conversation's queue goes on: one notification when it drains,
        // for its last answer.
        if (event.queued > 0) {
          return;
        }
        const title = await conversationTitle(client, event);
        try {
          listener({
            key: event.id,
            title,
            // A failure is announced as one, never with its error text.
            excerpt: event.outcome === "answered" ? answerExcerpt(event.content) : null,
            outcome: event.outcome,
          });
        } catch (error) {
          // Past the await, the store no longer catches for us: recorded here.
          log.error(`Could not announce the answer of conversation ${event.id}`, error);
        }
      }),
  };
}
