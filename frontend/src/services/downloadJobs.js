// What a plain download and the download of a model update do alike with their
// job (docs/guides/llms.md, "Polling and cancelling").

import i18n from "../i18n";
import { API_BASE_URL } from "../config/api";
import { tracedFetch } from "./api/client";
import { requestErrorText, responseError } from "../utils/apiErrors";
import { downloadFailureMessage, isRefusedDownload, refusalLevel } from "../utils/downloadErrors";

/**
 * POST the cancel of job `id`: `{outcome, message}`.
 *
 * "cancelled" when acknowledged; "ended" when the backend refuses because the
 * job is no longer running (400 STATE_CONFLICT: already completed, failed or
 * cancelled; 409: the files are complete and the download is being installed;
 * 422 "Download ended - cannot be cancelled": the transfer finished between two
 * polls); "failed" otherwise, recorded here, with the sentence that says it.
 */
export async function cancelDownloadJob(id, log) {
  try {
    const response = await tracedFetch(`${API_BASE_URL}/llms/downloads/${id}/cancel`, {
      method: "POST",
    });
    if (response.ok) {
      log.log(`Download cancelled for job ${id}`);
      return { outcome: "cancelled" };
    }
    if (response.status === 400 || response.status === 409 || response.status === 422) {
      log.log(`Download job ${id} had already ended when the cancel arrived`);
      return { outcome: "ended" };
    }
    // The sentence of the response's code, else of its status (#780).
    throw await responseError(response);
  } catch (error) {
    log.error("Failed to cancel download:", {
      error: String(error),
      detail: error.detail ?? null,
    });
    return {
      outcome: "failed",
      message: i18n.t("downloads:errors.cancelFailed", { detail: requestErrorText(error) }),
    };
  }
}

/**
 * Record that job `id` failed, and answer the sentence the user reads.
 *
 * The backend logged the traceback under this job; this side records that the
 * download the user started did not happen. The English message stays in the
 * log; the user reads the sentence of its code, in the interface language
 * (#780). The code is in the record's text: the bug counter reads it. A refusal
 * of what the user asked to download is info.
 */
export function recordFailedDownload(id, { error_code, error_message }, log) {
  const code = error_code || null;
  const details = { error: error_message || null };
  if (isRefusedDownload(code)) {
    log[refusalLevel(code)](`Download job ${id} refused (code=${code})`, details);
  } else {
    log.error(`Download job ${id} failed (code=${code ?? "none"})`, details);
  }
  return downloadFailureMessage(code);
}
