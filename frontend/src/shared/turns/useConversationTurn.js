import { useSyncExternalStore } from "react";
import { getSnapshot, subscribe } from "./turnStore";

/**
 * One conversation's turn snapshot (shared/turns/turnStore.js), live across
 * navigation: the page renders its fetched rows, then this snapshot's tail
 * (the settled turn not yet covered by a refetch, the live bubbles, the
 * queued messages). Stable between changes — a token flush produces a new
 * snapshot for this id only.
 */
export default function useConversationTurn(id) {
  return useSyncExternalStore(subscribe, () => getSnapshot(id));
}
