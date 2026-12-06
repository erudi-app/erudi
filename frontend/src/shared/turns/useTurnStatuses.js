import { useSyncExternalStore } from "react";
import { getStatuses, subscribe } from "./turnStore";

/**
 * The per-conversation turn statuses for the sidebar: a stable
 * `Map<id, { status, queued, titleDraft }>` (ids are strings, the route's
 * form). Its identity changes only when a status, a queued count or a title
 * draft changes — never on a token flush — so the history list re-renders
 * only when it has something new to show.
 */
export default function useTurnStatuses() {
  return useSyncExternalStore(subscribe, getStatuses);
}
