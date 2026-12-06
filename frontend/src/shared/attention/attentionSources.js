// Every source of answers the system notifications and the OS badges follow
// (attentionBridge.js describes a source). A new store of answers, such as
// the Arena's, joins by adding its source to this list.
import { createConversationAttentionSource } from "./conversationAttentionSource";

export const ATTENTION_SOURCES = [createConversationAttentionSource()];
