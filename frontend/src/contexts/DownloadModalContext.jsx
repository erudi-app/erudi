// src/contexts/DownloadModalContext.jsx
import React, {
  createContext,
  useContext,
  useState,
  useCallback,
  useEffect,
  useMemo,
  useRef,
} from "react";
import ReactDOM from "react-dom";
import { AnimatePresence } from "framer-motion";
import { useTranslation } from "react-i18next";
import ConfirmationModal from "../components/modals/ConfirmationModal";
import DownloadWidget from "../components/DownloadWidget";
import { API_BASE_URL } from "../config/api.js";
import { tracedFetch } from "../services/api/client";
import { createLogger } from "../utils/logger";
import {
  DOWNLOAD_CANCELLED,
  DOWNLOAD_STALLED,
  deriveDownloadPhase,
  downloadStalledMessage,
} from "../utils/downloadStatus";
import { downloadFailureMessage, isRefusedDownload, refusalLevel } from "../utils/downloadErrors";
import { isNetworkFailure, requestErrorText, responseError } from "../utils/apiErrors";
import useUpdateFollowUp from "../shared/hooks/useUpdateFollowUp";
import { UPDATE_STAGE, updateErrorMessage } from "../utils/modelUpdate";
const log = createLogger("DownloadModalContext");

// Poll cadence, and the stall guard on top of it (#315).
//
// The poll used to stop ONLY on a `completed` / `failed` / `cancelled` reply, so
// the day the backend stopped producing one (#291 strands the job at `running`
// with progress 100) it ran forever: 800+ requests over 25 minutes with the
// widget frozen, the sidebar dimmed and no way out of the app.
//
// The cap is scoped to FINALIZATION, not to the download as a whole. A transfer
// that is merely slow is still a healthy transfer -- a 70 GB pull on a bad line
// legitimately takes hours -- so it must never be killed by a timer. Once
// progress reaches 100% the bytes are in, and everything after that is local
// bookkeeping that should take seconds; if that has not moved for
// FINALIZE_STALL_TICKS consecutive polls, the job is not coming back on its own.
const POLL_INTERVAL_MS = 2000;
const FINALIZE_STALL_TICKS = 90; // 90 x 2s = 3 minutes stuck at 100%
// A refused cancel (the download was completing) resolves only once the job
// has ended, so the engine switch never restarts the backend under a
// download being installed; bounded by the same stall window.
const COMPLETING_WAIT_MS = FINALIZE_STALL_TICKS * POLL_INTERVAL_MS;

// The widget starts as a pill and opens by itself once the confirmation has
// gone and the first poll is about to land.
const AUTO_EXPAND_MS = 2000;

// Terminal states that need no action linger just long enough to be read
// (#292). A failure or a stall stays until the user dismisses it.
const COMPLETED_DISMISS_MS = 4000;
const CANCELLED_DISMISS_MS = 2500;

// What the widget shows of an update whose download is over (`updates`).
function updateView(t, { stage, errorCode, oldName, newName, keepOld, moves }) {
  const names = { name: oldName, target: newName };
  switch (stage) {
    case UPDATE_STAGE.MOVING:
      return {
        phase: "updating",
        label: t(moves ? "models:update.moving" : "models:update.finishing"),
      };
    case UPDATE_STAGE.DELETING:
      return {
        phase: "updating",
        label: t("models:update.deleting", names),
        message: t("models:update.deletingHint"),
      };
    case UPDATE_STAGE.UPDATED:
      return {
        phase: "completed",
        label: t("models:update.completed"),
        message: t(keepOld ? "models:update.installedToo" : "models:update.replaced", names),
      };
    default:
      return {
        phase: "failed",
        label: t(
          stage === UPDATE_STAGE.NOT_DELETED
            ? "models:update.notFinished"
            : "models:update.notApplied"
        ),
        message: updateErrorMessage(errorCode, names),
      };
  }
}

// The value outside a provider: no download, and nothing to cancel -- what the
// engine switch reads (`useEngineSwitch`), from pages rendered without the
// provider (tests). Nothing else: starting a download needs the provider, so
// `open` is absent rather than a silent no-op.
export const DownloadModalContext = createContext({
  isDownloading: false,
  isCompleting: false,
  cancelDownload: async () => {},
  updates: [],
});

export function DownloadModalProvider({ children }) {
  const { t } = useTranslation();
  const [model, setModel] = useState(null);
  const [isConfirmOpen, setIsConfirmOpen] = useState(false);
  const [warning, setWarning] = useState(null);
  // `isDownloading` is the consumer-facing "a job is in flight" flag (sidebar
  // dimming, bug-report icon). The widget outlives it: it stays mounted through
  // the terminal state until dismissed, which `isWidgetVisible` tracks.
  const [isDownloading, setIsDownloading] = useState(false);
  // A cancel was refused because the download is being installed: the
  // cancel waits for it to end (the engine switch says so meanwhile).
  const [isCompleting, setIsCompleting] = useState(false);
  const [isWidgetVisible, setIsWidgetVisible] = useState(false);
  const [isCollapsed, setIsCollapsed] = useState(true);
  const [progress, setProgress] = useState(0);
  const [status, setStatus] = useState("idle");
  const [timeLeft, setTimeLeft] = useState(null);
  const [totalBytes, setTotalBytes] = useState(0);
  const [errorMessage, setErrorMessage] = useState("");
  const [jobId, setJobId] = useState(null);
  // The update the current download is part of, or null for a plain download.
  const [downloadUpdate, setDownloadUpdate] = useState(null);
  // Completion exposed as observable context STATE, not only as a stored callback.
  // A per-download onComplete can be overwritten by another opener (the ref is a
  // singleton) or lost when the page that registered it unmounts mid-download.
  // A monotonic counter lets any mounted consumer react to "a download finished"
  // regardless of who started it or whether it remounted since (#205). The steps
  // of an update bump it too: each changes the installed models or what uses
  // them.
  const [completionCount, setCompletionCount] = useState(0);
  const [lastCompletedAt, setLastCompletedAt] = useState(null);

  // The same update, for the poll that concludes its download.
  const downloadUpdateRef = useRef(null);
  const attachRef = useRef(null);
  const followUp = useUpdateFollowUp({
    onDownload: useCallback((info, job) => attachRef.current(info, job), []),
    onModelsChanged: useCallback(() => setCompletionCount((c) => c + 1), []),
    // Why it stopped, and Dismiss, are in the open panel only.
    onStopped: useCallback(() => setIsCollapsed(false), []),
  });
  const { remember, forget, follow } = followUp;

  const intervalRef = useRef(null);
  const expandTimerRef = useRef(null);
  const dismissTimerRef = useRef(null);
  const callbacksRef = useRef({ onComplete: null, onError: null });
  // Stall guard state (#315): the last (status, progress) pair seen and how many
  // consecutive polls have reported it unchanged while at 100%.
  const stallRef = useRef({ signature: null, ticks: 0 });
  // The job the poll is allowed to act on. Cleared on cancel so a poll reply
  // already in flight cannot resurrect a job the backend has just dropped.
  const activeJobRef = useRef(null);
  // The start POST while it is on the wire (no job id yet), and whether a
  // cancel arrived during it: the job the backend is creating must then be
  // cancelled as soon as its id is known, and never polled.
  const startRef = useRef(null);
  const cancelRequestedRef = useRef(false);

  useEffect(
    () => () => {
      clearInterval(intervalRef.current);
      clearTimeout(expandTimerRef.current);
      clearTimeout(dismissTimerRef.current);
    },
    []
  );

  const toggleCollapse = useCallback(() => {
    setIsCollapsed((c) => !c);
  }, []);

  const dismissWidget = useCallback(() => {
    clearTimeout(dismissTimerRef.current);
    setIsWidgetVisible(false);
  }, []);

  // A terminal failure must be readable at once: the pill alone would only say
  // "Download failed" with no model, no detail and no Dismiss until the 2 s
  // auto-expand (or a click) came round.
  const revealPanel = useCallback(() => {
    clearTimeout(expandTimerRef.current);
    setIsCollapsed(false);
  }, []);

  const scheduleDismiss = useCallback((delayMs) => {
    clearTimeout(dismissTimerRef.current);
    dismissTimerRef.current = setTimeout(() => setIsWidgetVisible(false), delayMs);
  }, []);

  // `warn` (ConfirmationModal's `warning`) is what to say of a model this
  // computer may not run well.
  const open = useCallback((selectedModel, { onComplete, onError, warning: warn } = {}) => {
    setModel(selectedModel);
    setWarning(warn ?? null);
    callbacksRef.current = { onComplete, onError };
    setErrorMessage("");
    setIsConfirmOpen(true);
  }, []);

  const cancelConfirm = useCallback(() => setIsConfirmOpen(false), []);

  // The current download is (no longer) part of an update.
  const takeUpdate = useCallback((info) => {
    downloadUpdateRef.current = info;
    setDownloadUpdate(info);
  }, []);
  // Its download is over and nothing follows: a failure, a cancel.
  const dropUpdate = useCallback(() => {
    if (downloadUpdateRef.current) forget(downloadUpdateRef.current.jobId);
    takeUpdate(null);
  }, [forget, takeUpdate]);

  // Local settle shared by every cancel path: the acknowledged one, the
  // no-job-yet one, the endpoint-failed one and the poll's 404.
  const settleCancelled = useCallback(() => {
    activeJobRef.current = null;
    clearInterval(intervalRef.current);
    setIsDownloading(false);
    setProgress(0);
    setStatus(DOWNLOAD_CANCELLED);
    dropUpdate();
    scheduleDismiss(CANCELLED_DISMISS_MS);
  }, [scheduleDismiss, dropUpdate]);

  const checkDownloadStatus = useCallback(
    async (id) => {
      try {
        const res = await tracedFetch(`${API_BASE_URL}/llms/downloads/${id}/status`);
        if (activeJobRef.current !== id) {
          return;
        }
        if (!res.ok) {
          if (res.status === 404) {
            // The job no longer exists (most likely cancelled and cleaned up).
            settleCancelled();
            return;
          }
          throw new Error(`Server responded with ${res.status}: ${res.statusText}`);
        }
        const data = await res.json();
        setProgress(data.progress);
        setStatus(data.status);
        setTimeLeft(data.time_left);
        setTotalBytes(data.total_bytes ?? 0);

        const isTerminal =
          data.status === "completed" ||
          data.status === "failed" ||
          data.status === DOWNLOAD_CANCELLED;

        // Stall guard (#315). Only armed once the transfer is done: past 100% the
        // job is finalizing locally, so an unchanging reply means it is wedged,
        // not slow.
        if (!isTerminal && (data.progress ?? 0) >= 100) {
          const signature = `${data.status}:${Math.floor(data.progress ?? 0)}`;
          if (stallRef.current.signature === signature) {
            stallRef.current.ticks += 1;
          } else {
            stallRef.current = { signature, ticks: 1 };
          }
          if (stallRef.current.ticks >= FINALIZE_STALL_TICKS) {
            clearInterval(intervalRef.current);
            stallRef.current = { signature: null, ticks: 0 };
            log.error(
              `Download job ${id} stuck at 100% in status "${data.status}" for ` +
                `${FINALIZE_STALL_TICKS} polls; giving up on the status poll`
            );
            // Concluded once: a later reply (a refused cancel's wait) is ignored.
            activeJobRef.current = null;
            setIsDownloading(false);
            setStatus(DOWNLOAD_STALLED);
            setErrorMessage(downloadStalledMessage());
            revealPanel();
            callbacksRef.current.onError?.(DOWNLOAD_STALLED);
            return;
          }
        } else {
          stallRef.current = { signature: null, ticks: 0 };
        }

        if (isTerminal) {
          clearInterval(intervalRef.current);
          // Concluded once: a second reply for this job (the explicit check a
          // refused cancel makes, racing a tick) is ignored above.
          activeJobRef.current = null;
          setIsDownloading(false);
          const update = downloadUpdateRef.current;
          if (update && data.status === "completed") {
            // The new model is on the disk; the update goes on without the
            // download, whose place in the widget it takes.
            takeUpdate(null);
            setIsWidgetVisible(false);
            follow(update, data);
            return;
          }
          dropUpdate();
          if (data.status === "completed") {
            setCompletionCount((c) => c + 1);
            setLastCompletedAt(Date.now());
            scheduleDismiss(COMPLETED_DISMISS_MS);
            callbacksRef.current.onComplete?.();
          } else if (data.status === DOWNLOAD_CANCELLED) {
            scheduleDismiss(CANCELLED_DISMISS_MS);
            callbacksRef.current.onError?.(DOWNLOAD_CANCELLED);
          } else {
            // The backend logged the traceback under this job; this side
            // records that the download the user started did not happen.
            // The English message stays in the log; the user reads the
            // sentence of its code, in the interface language (#780).
            // The code is in the record's text: the bug counter reads it.
            // A refusal of what the user asked to download is info.
            const code = data.error_code || null;
            if (isRefusedDownload(code)) {
              log[refusalLevel(code)](`Download job ${id} refused (code=${code})`, {
                error: data.error_message || null,
              });
            } else {
              log.error(`Download job ${id} failed (code=${code ?? "none"})`, {
                error: data.error_message || null,
              });
            }
            const errorMsg = downloadFailureMessage(code);
            setErrorMessage(errorMsg);
            revealPanel();
            callbacksRef.current.onError?.({
              message: errorMsg,
              code,
              error_message: data.error_message || null,
            });
          }
        }
      } catch (err) {
        if (activeJobRef.current !== id) {
          // The job was cancelled while this poll was on the wire (the engine
          // switch then restarts the backend under it): its failure says
          // nothing about a download the user still has.
          return;
        }
        log.error(`Status check failed for download job ${id}; polling stopped`, err);
        // Concluded once: the error is said once, whoever polls next.
        activeJobRef.current = null;
        clearInterval(intervalRef.current);
        setIsDownloading(false);
        const errorMsg = t("downloads:errors.pollFailed");
        setErrorMessage(errorMsg);
        revealPanel();
        callbacksRef.current.onError?.({
          message: errorMsg,
          code: null,
          error_message: String(err),
        });
      }
    },
    [t, scheduleDismiss, settleCancelled, revealPanel, takeUpdate, dropUpdate, follow]
  );

  // POST the cancel for `id`. "cancelled" when acknowledged; "ended" when the
  // backend refuses because the job is no longer running (400 STATE_CONFLICT:
  // already completed, failed or cancelled; 409: the files are complete and
  // the download is being installed; 422 "Download ended - cannot be
  // cancelled": the transfer finished between two polls); "failed" otherwise,
  // recorded here.
  const requestCancel = useCallback(
    async (id) => {
      try {
        const response = await tracedFetch(`${API_BASE_URL}/llms/downloads/${id}/cancel`, {
          method: "POST",
        });
        if (response.ok) {
          log.log(`Download cancelled for job ${id}`);
          return "cancelled";
        }
        if (response.status === 400 || response.status === 409 || response.status === 422) {
          log.log(`Download job ${id} had already ended when the cancel arrived`);
          return "ended";
        }
        // The sentence of the response's code, else of its status (#780).
        throw await responseError(response);
      } catch (error) {
        log.error("Failed to cancel download:", {
          error: String(error),
          detail: error.detail ?? null,
        });
        setErrorMessage(t("downloads:errors.cancelFailed", { detail: requestErrorText(error) }));
        return "failed";
      }
    },
    [t]
  );

  // The widget starts over, for a download about to be polled.
  const showStarting = useCallback(() => {
    clearTimeout(dismissTimerRef.current);
    setIsWidgetVisible(true);
    setIsCollapsed(true);
    setIsDownloading(true);
    setStatus("pending");
    setProgress(0);
    setTimeLeft(null);
    setTotalBytes(0);
    setErrorMessage("");

    clearTimeout(expandTimerRef.current);
    expandTimerRef.current = setTimeout(() => setIsCollapsed(false), AUTO_EXPAND_MS);
  }, []);

  const pollJob = useCallback(
    (id) => {
      // Keep the job id around for cancellation.
      setJobId(id);
      activeJobRef.current = id;
      stallRef.current = { signature: null, ticks: 0 };
      clearInterval(intervalRef.current);
      intervalRef.current = setInterval(() => checkDownloadStatus(id), POLL_INTERVAL_MS);
    },
    [checkDownloadStatus]
  );

  const attachUpdate = useCallback(
    (info, job) => {
      setModel({ name: info.newName });
      callbacksRef.current = {};
      takeUpdate(info);
      showStarting();
      setProgress(job.progress ?? 0);
      setStatus(job.status);
      pollJob(info.jobId);
      // A download that ended while no window was there says so at once.
      if (job.status === "failed") checkDownloadStatus(info.jobId);
    },
    [takeUpdate, showStarting, pollJob, checkDownloadStatus]
  );
  useEffect(() => {
    attachRef.current = attachUpdate;
  }, [attachUpdate]);

  // Start the update the user confirmed from its preview
  // (`GET /llms/{id}/update`). Rejects with `responseError`'s error when the
  // backend refuses it: the page asks again or says why.
  const startUpdate = useCallback(
    async (preview, keepOld) => {
      const res = await tracedFetch(`${API_BASE_URL}/llms/${preview.llm_id}/update`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          target_base_repo: preview.target.base_repo,
          keep_old: keepOld,
        }),
      });
      if (!res.ok) throw await responseError(res);
      const job = await res.json();
      const info = {
        jobId: job.id,
        oldId: preview.llm_id,
        oldName: preview.name,
        newName: preview.target.name,
        keepOld,
        moves: preview.conversation_count + preview.assistant_count > 0,
      };
      remember(info);
      if (job.status === "completed") follow(info, job);
      else attachUpdate(info, job);
    },
    [remember, follow, attachUpdate]
  );

  const handleConfirm = useCallback(async () => {
    setIsConfirmOpen(false);
    takeUpdate(null);
    showStarting();

    cancelRequestedRef.current = false;
    let startSettled;
    startRef.current = new Promise((resolve) => {
      startSettled = resolve;
    });
    try {
      // Catalog models download by id; HF live-search hits have no id, so they
      // download by repo link via the dedicated endpoint (#122). Either way the
      // backend returns a DownloadJob we poll identically.
      const res =
        typeof model.id === "number"
          ? await tracedFetch(`${API_BASE_URL}/llms/${model.id}/download`, { method: "POST" })
          : await tracedFetch(`${API_BASE_URL}/llms/download/huggingface`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                link: model.link,
                name: model.name,
                type: model.type || null,
                // Preserve an unmeasured size as null instead of laundering it into
                // a plausible 7.0 (#201); the backend stores NULL = size unknown.
                param_size: model.param_size ?? null,
                quantized: model.quantized !== false,
                category: model.category || "general",
                // The date the search card showed stays on the downloaded card (#561).
                published_at: model.publishedAt ?? null,
              }),
            });
      if (!res.ok) {
        // The sentence of the response's code, else of its status, in the
        // interface language; the backend's English one goes to the log (#780).
        const answer = await responseError(res);
        const refused = new Error(t("downloads:errors.startFailed", { detail: answer.message }));
        refused.refused = true;
        refused.code = answer.code;
        refused.detail = answer.detail;
        throw refused;
      }
      const job = await res.json();

      if (cancelRequestedRef.current) {
        // Cancelled while the start was on the wire: the widget has already
        // settled as cancelled. Cancel the job the backend just created, and
        // never poll it (an engine switch is about to restart the backend).
        await requestCancel(job.id);
        return;
      }

      pollJob(job.id);
    } catch (err) {
      if (cancelRequestedRef.current) {
        // A start that failed after the user cancelled it left nothing to
        // cancel; reporting it would contradict the "cancelled" on screen.
        return;
      }
      log.error("Download start error:", { error: String(err), detail: err.detail ?? null });
      // A refused start says its own translated sentence; a request that got
      // no answer, or any other failure, says one of ours, never the
      // runtime's English text.
      let errorMsg = t("downloads:errors.unexpected");
      if (err.refused) {
        errorMsg = err.message;
      } else if (isNetworkFailure(err)) {
        errorMsg = t("downloads:errors.startFailed", {
          detail: t("errors:connection.unreachable.title"),
        });
      }
      setErrorMessage(errorMsg);
      revealPanel();
      setIsDownloading(false);
      callbacksRef.current.onError?.({
        message: errorMsg,
        code: err.refused ? (err.code ?? null) : null,
        error_message: err.detail ?? String(err),
      });
    } finally {
      startRef.current = null;
      startSettled();
    }
  }, [model, pollJob, t, revealPanel, requestCancel, takeUpdate, showStarting]);

  const cancelDownload = useCallback(async () => {
    if (!jobId) {
      // No job id yet: settle locally at once. When the start is still on the
      // wire, wait for it: it cancels the job it creates (see handleConfirm),
      // so a caller about to restart the backend (the engine switch) does so
      // only once that job is gone.
      settleCancelled();
      callbacksRef.current.onError?.(DOWNLOAD_CANCELLED);
      if (startRef.current) {
        cancelRequestedRef.current = true;
        await startRef.current;
      }
      return;
    }

    const outcome = await requestCancel(jobId);
    if (outcome === "ended") {
      // Nothing was cancelled: the job ended on its own between two polls, or
      // it is being installed (409). Let its status conclude it (a completed
      // model is counted and shown as such) rather than claim a cancel the
      // backend refused, and return only once it has: the engine switch
      // restarts the backend right after this resolves.
      // This loop owns the polling meanwhile (the interval is stopped), and
      // ends with the job: completed, failed, a declared stall, or a failed
      // poll, each concluded once by checkDownloadStatus.
      clearInterval(intervalRef.current);
      setIsCompleting(true);
      try {
        const giveUpAt = Date.now() + COMPLETING_WAIT_MS;
        await checkDownloadStatus(jobId);
        while (activeJobRef.current === jobId && Date.now() < giveUpAt) {
          await new Promise((resolve) => setTimeout(resolve, POLL_INTERVAL_MS));
          if (activeJobRef.current === jobId) await checkDownloadStatus(jobId);
        }
      } finally {
        setIsCompleting(false);
      }
      return;
    }

    // A status poll may already have concluded the job as cancelled while the
    // cancel request waited for the transfer to stop: report it once.
    if (activeJobRef.current !== jobId) return;
    // The backend drops the job on acknowledgement: one more status poll would
    // only be answered with a not-found warning in its log. Settle locally
    // right away -- and do the same when the cancel call itself failed, so the
    // user is never left with a widget they cannot get rid of.
    settleCancelled();
    callbacksRef.current.onError?.(DOWNLOAD_CANCELLED);
  }, [jobId, settleCancelled, requestCancel, checkDownloadStatus]);

  // What the widget renders, derived from the raw job state above. Bytes and
  // speed come from the status reply's `total_bytes` and `time_left`: the
  // backend's ETA is remaining / rate, so rate = remaining / ETA.
  const phase = deriveDownloadPhase({ status, progress, errorMessage });
  const downloadedBytes = totalBytes > 0 ? (totalBytes * (progress ?? 0)) / 100 : null;
  const speedBytesPerSec =
    phase === "downloading" && totalBytes > 0 && timeLeft > 0
      ? (totalBytes - downloadedBytes) / timeLeft
      : null;

  // Every update under way or not yet dismissed, the one downloading included.
  const updates = useMemo(
    () => [
      ...followUp.updates,
      ...(downloadUpdate && isDownloading
        ? [{ ...downloadUpdate, stage: UPDATE_STAGE.DOWNLOADING, progress: progress ?? 0 }]
        : []),
    ],
    [followUp.updates, downloadUpdate, isDownloading, progress]
  );
  // The widget is the download's while there is one, then the oldest update's.
  const shownUpdate = isWidgetVisible
    ? null
    : followUp.updates.find((update) => update.stage !== null);

  const portalRoot = typeof document === "undefined" ? null : document.getElementById("modal-root");

  return (
    <DownloadModalContext.Provider
      value={{
        open,
        isDownloading,
        isCompleting,
        // The widget's Cancel, also used by the engine switch: the restart it
        // needs would otherwise kill the download mid-transfer.
        cancelDownload,
        completionCount,
        lastCompletedAt,
        startUpdate,
        updates,
      }}
    >
      {children}

      {portalRoot &&
        ReactDOM.createPortal(
          <>
            {isConfirmOpen && (
              <ConfirmationModal
                isOpen
                onCancel={cancelConfirm}
                onConfirm={handleConfirm}
                text={model?.name}
                warning={warning}
              />
            )}
            <AnimatePresence>
              {isWidgetVisible && (
                <DownloadWidget
                  key="download-widget"
                  modelName={model?.name ?? ""}
                  phase={phase}
                  progress={progress ?? 0}
                  timeLeft={timeLeft}
                  totalBytes={totalBytes}
                  downloadedBytes={downloadedBytes}
                  speedBytesPerSec={speedBytesPerSec}
                  message={errorMessage}
                  collapsed={isCollapsed}
                  onToggleCollapse={toggleCollapse}
                  onCancel={cancelDownload}
                  onDismiss={dismissWidget}
                />
              )}
              {shownUpdate && (
                <DownloadWidget
                  key="download-widget"
                  modelName={shownUpdate.newName}
                  progress={100}
                  collapsed={isCollapsed}
                  onToggleCollapse={toggleCollapse}
                  onDismiss={() => followUp.dismiss(shownUpdate.jobId)}
                  {...updateView(t, shownUpdate)}
                />
              )}
            </AnimatePresence>
          </>,
          portalRoot
        )}
    </DownloadModalContext.Provider>
  );
}

export function useDownloadModal() {
  return useContext(DownloadModalContext);
}
