import { useSyncExternalStore } from "react";
import { getArenaSnapshot, getArenaStatus, subscribeArena } from "./arenaStore";

/**
 * The Arena's snapshot (shared/turns/arenaStore.js), live across navigation:
 * the panels, what they are doing, the last word about a waiting prompt.
 */
export default function useArena() {
  return useSyncExternalStore(subscribeArena, getArenaSnapshot);
}

/**
 * The Arena's status alone ("approval", "streaming", "queued",
 * "done-unseen", "error-unseen", "idle"): what the sidebar's Arena entry shows, re-rendered
 * only when it changes.
 */
export function useArenaStatus() {
  return useSyncExternalStore(subscribeArena, getArenaStatus);
}
