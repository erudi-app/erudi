import { useCallback, useEffect, useState } from "react";
import apiClient from "../../services/api/client";
import { createLogger } from "../../utils/logger";

const log = createLogger("useConversationFolder");

// How often a folder is looked for: while it is missing, so that it comes
// back by itself (a disk plugged in again), and while it is there.
export const MISSING_POLL_MS = 5_000;
export const PRESENT_POLL_MS = 30_000;

/**
 * Whether the folder the user chose for conversation `id` is there (#541).
 * `folder` is the conversation's (`{path, name, parent}`), null for a free
 * conversation, which asks nothing. Read when the conversation opens, when
 * the window gets the focus back, and on a timer; a read that fails keeps the
 * last answer.
 * @returns {{missing: boolean, check: () => Promise<void>}}
 */
export default function useConversationFolder(id, folder) {
  const path = folder?.path ?? null;
  const key = path === null ? null : `${id}:${path}`;
  // The answer names what it is about: another conversation's never shows.
  const [answer, setAnswer] = useState({ key: null, missing: false });
  const missing = key !== null && answer.key === key && answer.missing;

  const check = useCallback(async () => {
    if (key === null) return;
    try {
      const { exists } = await apiClient.get(`/conversations/${id}/workdir`, {
        silentFailure: true,
      });
      setAnswer({ key, missing: exists === false });
    } catch (err) {
      log.info("The conversation's folder was not checked", err);
    }
  }, [id, key]);

  useEffect(() => {
    if (key === null) return undefined;
    const first = setTimeout(check, 0);
    const timer = setInterval(check, missing ? MISSING_POLL_MS : PRESENT_POLL_MS);
    window.addEventListener("focus", check);
    return () => {
      clearTimeout(first);
      clearInterval(timer);
      window.removeEventListener("focus", check);
    };
  }, [key, check, missing]);

  return { missing, check };
}
