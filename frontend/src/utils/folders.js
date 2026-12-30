// The folder a conversation works in (#541), as the interface speaks of it.
import i18n from "../i18n";
import { requestErrorText } from "./apiErrors";

/** The backend's code when a folder cannot be worked in; the reason beside it. */
export const FOLDER_REFUSED = "FOLDER_REFUSED";

/**
 * The sentence for a request that failed on its folder: why the backend
 * refuses it (`chat:folder.refused.<reason>`), else the request's own error.
 */
export function folderRefusalText(err) {
  const reason = err?.data?.error?.detail?.reason ?? err?.reason;
  const key = `chat:folder.refused.${reason}`;
  if (reason && i18n.exists(key)) return i18n.t(key);
  return requestErrorText(err);
}
