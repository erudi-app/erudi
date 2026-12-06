// Every source of answers the system notifications and the OS badges follow
// (attentionBridge.js describes a source): the conversations and the Arena. A
// new store of answers joins by adding its source to this list.
import { createArenaAttentionSource } from "./arenaAttentionSource";
import { createConversationAttentionSource } from "./conversationAttentionSource";
import { arenaViewed, getArenaStatus, onArenaEnded, subscribeArena } from "../turns/arenaStore";

export const ATTENTION_SOURCES = [
  createConversationAttentionSource(),
  createArenaAttentionSource({
    store: {
      subscribe: subscribeArena,
      getStatus: getArenaStatus,
      isViewing: arenaViewed,
      onEnded: onArenaEnded,
    },
  }),
];
