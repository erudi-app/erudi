import { API_BASE_URL } from "../config/api.js";
import { tracedFetch } from "../services/api/client";
import { formatDate } from "../i18n/format";
import { withNotices } from "./answerNotices";
import { responseError } from "./apiErrors";
import { buildConversationMarkdown } from "./conversationMarkdown";
import { withCuratedTurn } from "./curatedTurns";
import { splitInterruptedAnswer } from "./interruptedAnswer";
import { exportedApprovalLine, withoutApprovalMarker } from "./permissions";
import { permissionItemsOf } from "./traceEvents";

// The renderer's half of "Export as Markdown" (#430), shared by the history row
// and a conversation's /export (typed, or from the composer's "+" menu). It
// fetches the conversation, writes its Markdown
// in the interface language and hands the title and the text to the main
// process (`window.exportAPI`), which opens the save dialog and writes the file.
// The renderer never names a path.

/** The labels of the Markdown, in the interface language of `t`. */
export function exportLabels(conversation, t) {
  const date = conversation.created_at ? formatDate(conversation.created_at) : "";
  return {
    untitled: t("chat:conversation.untitled"),
    user: t("chat:export.user"),
    assistant: t("chat:export.assistant"),
    attachment: t("chat:export.attachment"),
    image: t("chat:export.image"),
    created: date ? t("chat:export.created", { date }) : "",
    compaction: (count) =>
      count > 0 ? t("chat:export.compaction", { count }) : t("chat:export.compactionNoCount"),
    // An answer as the conversation shows it: its permission requests (one
    // line each, how they were answered), its notes (#764) and its curated
    // line (#690) in the interface language, and an interrupted answer's
    // label in place of its stored line; an answer paused on a card keeps
    // its notes, never its pending line.
    answer: (content, trace) => {
      const approvals = permissionItemsOf(trace)
        .filter((item) => item.kind === "approval")
        .map((item) => `*${exportedApprovalLine(item.request, item.decision)}*`);
      const shown = withoutApprovalMarker(content);
      const text = shown.trim() || shown === content ? exportedAnswer(shown, trace, t) : "";
      return [...approvals, text].filter(Boolean).join("\n\n");
    },
  };
}

function exportedAnswer(content, trace, t) {
  const interrupted = splitInterruptedAnswer(content, trace);
  if (!interrupted.interrupted) {
    return withCuratedTurn(withNotices(content, trace), trace);
  }
  const label = `*${t("chat:message.interrupted")}*`;
  const notes = withNotices(interrupted.content, trace);
  return notes ? `${notes}\n\n${label}` : label;
}

/**
 * Export one conversation to a Markdown file the user chooses.
 *
 * @param {number|string} id - The conversation to export.
 * @param {object} options
 * @param {Function} options.t - i18next `t`.
 * @param {Function} [options.fetcher] - `tracedFetch`, replaceable in tests.
 * @returns {Promise<{status: "saved"|"cancelled"}>}
 * @throws When the conversation cannot be read or is ephemeral, the bridge is
 *   missing, or the main process could not save: the message is a sentence
 *   of the interface, `detail` (when set) the English cause for the log.
 */
export async function exportConversation(id, { t, fetcher = tracedFetch }) {
  const save = window.exportAPI?.saveMarkdown;
  if (typeof save !== "function") {
    throw new Error(t("chat:export.errors.bridgeUnavailable"));
  }
  const response = await fetcher(`${API_BASE_URL}/conversations/${id}`);
  if (!response.ok) {
    // Shown to the user: the interface's sentence for the failure (#780);
    // the backend's English one is the error's `detail`, for the log.
    throw await responseError(response);
  }
  const conversation = await response.json();
  // An ephemeral conversation (#428) is never written to a file: its /export
  // is refused before it gets here and its history row does not exist.
  if (conversation.ephemeral) {
    throw new Error(t("chat:export.errors.ephemeral"));
  }
  const text = buildConversationMarkdown(conversation, exportLabels(conversation, t));
  const result = await save({ title: conversation.name, text });
  if (result?.status === "saved" || result?.status === "cancelled") {
    return { status: result.status };
  }
  const failed = new Error(t("chat:export.errors.saveFailed"));
  failed.detail = `main answered ${result?.status ?? "nothing"}`;
  throw failed;
}
