import { useSyncExternalStore } from "react";
import { getArenaSnapshot, getArenaStatus, subscribeArena } from "./arenaStore";

/**
 * The Arena's snapshot (shared/turns/arenaStore.js), live across navigation:
 * the panels with their messages, the comparison running, the Arena's queue.
 */
export default function useArena() {
  return useSyncExternalStore(subscribeArena, getArenaSnapshot);
}

/**
 * The Arena's status alone ("streaming", "queued", "done-unseen",
 * "error-unseen", "idle"): what the sidebar's Arena entry shows, re-rendered
 * only when it changes.
 */
export function useArenaStatus() {
  return useSyncExternalStore(subscribeArena, getArenaStatus);
}
