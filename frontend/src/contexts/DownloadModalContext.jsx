// src/contexts/DownloadModalContext.jsx
import React, { createContext, useContext, useState, useCallback, useEffect, useRef } from "react";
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
import { transferReadouts, widgetOrder } from "../utils/downloadWidget";
import { isNetworkFailure, responseError } from "../utils/apiErrors";
import { UPDATE_STAGE, updateErrorMessage } from "../utils/modelUpdate";
import { cancelDownloadJob, recordFailedDownload } from "../services/downloadJobs";
import useUpdateFollowUp from "../shared/hooks/useUpdateFollowUp";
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

// What the widget shows of a model update (an entry of `useUpdateFollowUp`).
function updateView(t, update) {
  const { stage, status, stalled, errorCode, oldName, newName, keepOld, moves } = update;
  const names = { name: oldName, target: newName };
  switch (stage) {
    case UPDATE_STAGE.DOWNLOADING: {
      const { progress, timeLeft, totalBytes, cancelError } = update;
      const phase = stalled ? DOWNLOAD_STALLED : deriveDownloadPhase({ status, progress });
      const message = stalled ? downloadStalledMessage() : cancelError;
      return { phase, progress, timeLeft, totalBytes, message };
    }
    case UPDATE_STAGE.DOWNLOAD_ENDED:
      return { phase: status, message: update.message };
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

const isUpdateDownloading = ({ stage, stalled }) => stage === UPDATE_STAGE.DOWNLOADING && !stalled;

// The widget's id of a plain download; an update's is its job.
const PLAIN_DOWNLOAD = "download";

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
  // The model the question on screen is about: `model` keeps naming the
  // download under way until this one is confirmed.
  const [asked, setAsked] = useState(null);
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
  // Completion exposed as observable context STATE, not only as a stored callback.
  // A per-download onComplete can be overwritten by another opener (the ref is a
  // singleton) or lost when the page that registered it unmounts mid-download.
  // A monotonic counter lets any mounted consumer react to "a download finished"
  // regardless of who started it or whether it remounted since (#205). The steps
  // of a model update bump it too: each changes the installed models or what
  // uses them.
  const [completionCount, setCompletionCount] = useState(0);
  const [lastCompletedAt, setLastCompletedAt] = useState(null);
  // When this download stopped, and which line of the widget the user brought
  // to the front (utils/downloadWidget.js).
  const [stoppedAt, setStoppedAt] = useState(null);
  const [picked, setPicked] = useState(null);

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
    setPicked(null);
  }, []);

  const followUp = useUpdateFollowUp({
    onModelsChanged: useCallback(() => setCompletionCount((c) => c + 1), []),
    onStopped: revealPanel,
  });
  const {
    start: followUpdate,
    cancel: cancelUpdate,
    clearEnded,
    dismiss: dismissUpdate,
  } = followUp;

  // This download waits for the user: a failure, a stall.
  const stopHere = useCallback(() => {
    setStoppedAt(Date.now());
    revealPanel();
  }, [revealPanel]);

  // Something starts: the pill, which opens by itself, over whatever had ended.
  const showStarting = useCallback(() => {
    clearEnded();
    setPicked(null);
    setIsCollapsed(true);
    clearTimeout(expandTimerRef.current);
    expandTimerRef.current = setTimeout(() => setIsCollapsed(false), AUTO_EXPAND_MS);
  }, [clearEnded]);

  const scheduleDismiss = useCallback((delayMs) => {
    clearTimeout(dismissTimerRef.current);
    dismissTimerRef.current = setTimeout(() => setIsWidgetVisible(false), delayMs);
  }, []);

  // `warn` (ConfirmationModal's `warning`) is what to say of a model this
  // computer may not run well.
  const open = useCallback((selectedModel, { onComplete, onError, warning: warn } = {}) => {
    setAsked(selectedModel);
    setWarning(warn ?? null);
    callbacksRef.current = { onComplete, onError };
    setErrorMessage("");
    setIsConfirmOpen(true);
  }, []);

  const cancelConfirm = useCallback(() => setIsConfirmOpen(false), []);

  // Local settle shared by every cancel path: the acknowledged one, the
  // no-job-yet one, the endpoint-failed one and the poll's 404.
  const settleCancelled = useCallback(() => {
    activeJobRef.current = null;
    clearInterval(intervalRef.current);
    setIsDownloading(false);
    setProgress(0);
    setStatus(DOWNLOAD_CANCELLED);
    scheduleDismiss(CANCELLED_DISMISS_MS);
  }, [scheduleDismiss]);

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
            stopHere();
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
          if (data.status === "completed") {
            setCompletionCount((c) => c + 1);
            setLastCompletedAt(Date.now());
            scheduleDismiss(COMPLETED_DISMISS_MS);
            callbacksRef.current.onComplete?.();
          } else if (data.status === DOWNLOAD_CANCELLED) {
            scheduleDismiss(CANCELLED_DISMISS_MS);
            callbacksRef.current.onError?.(DOWNLOAD_CANCELLED);
          } else {
            const errorMsg = recordFailedDownload(id, data, log);
            setErrorMessage(errorMsg);
            stopHere();
            callbacksRef.current.onError?.({
              message: errorMsg,
              code: data.error_code || null,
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
        stopHere();
        callbacksRef.current.onError?.({
          message: errorMsg,
          code: null,
          error_message: String(err),
        });
      }
    },
    [t, scheduleDismiss, settleCancelled, stopHere]
  );

  // `cancelDownloadJob`, with the sentence of a cancel that failed on screen.
  const requestCancel = useCallback(async (id) => {
    const { outcome, message } = await cancelDownloadJob(id, log);
    if (message) setErrorMessage(message);
    return outcome;
  }, []);

  const handleConfirm = useCallback(async () => {
    setIsConfirmOpen(false);
    clearTimeout(dismissTimerRef.current);
    showStarting();
    const model = asked;
    setModel(model);
    setIsWidgetVisible(true);
    setIsDownloading(true);
    setStatus("pending");
    setProgress(0);
    setTimeLeft(null);
    setTotalBytes(0);
    setErrorMessage("");
    setStoppedAt(null);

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

      // Keep the job id around for cancellation.
      setJobId(job.id);
      activeJobRef.current = job.id;

      stallRef.current = { signature: null, ticks: 0 };
      intervalRef.current = setInterval(() => {
        checkDownloadStatus(job.id);
      }, POLL_INTERVAL_MS);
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
      stopHere();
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
  }, [asked, checkDownloadStatus, t, showStarting, stopHere, requestCancel]);

  // Start the update the user confirmed from its preview
  // (`GET /llms/{id}/update`). Rejects with `responseError`'s error when the
  // backend refuses it: the page asks again or says why. It is started with
  // nothing else downloading (409 `download_running`); a plain download started
  // meanwhile is accepted by the backend and runs beside it.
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
      // Nothing of a download that ended is left to read.
      if (activeJobRef.current === null && startRef.current === null) dismissWidget();
      showStarting();
      followUpdate(
        {
          jobId: job.id,
          oldId: preview.llm_id,
          oldName: preview.name,
          newName: preview.target.name,
          keepOld,
          moves: preview.conversation_count + preview.assistant_conversation_count > 0,
        },
        job
      );
    },
    [dismissWidget, showStarting, followUpdate]
  );

  const cancelPlainDownload = useCallback(async () => {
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

  const { updates } = followUp;
  const downloadingUpdates = updates.filter(isUpdateDownloading);

  // Everything that downloads is cancelled: what the engine switch needs before
  // it restarts the backend.
  const cancelDownload = async () => {
    const jobs = downloadingUpdates.map((update) => cancelUpdate(update.jobId));
    if (isDownloading || jobs.length === 0) jobs.push(cancelPlainDownload());
    await Promise.all(jobs);
  };

  // What the widget has to show (utils/downloadWidget.js).
  const [front, ...others] = widgetOrder([
    ...updates
      .filter((update) => update.stage !== null && !update.hidden)
      .map((update) => ({
        id: update.jobId,
        modelName: update.newName,
        progress: 100,
        stoppedAt: update.stoppedAt,
        ...updateView(t, update),
      })),
    ...(isWidgetVisible
      ? [
          {
            id: PLAIN_DOWNLOAD,
            modelName: model?.name ?? "",
            phase: deriveDownloadPhase({ status, progress, errorMessage }),
            progress: progress ?? 0,
            timeLeft,
            totalBytes,
            message: errorMessage,
            stoppedAt,
          },
        ]
      : []),
  ]).sort((a, b) => Number(b.id === picked) - Number(a.id === picked));

  const portalRoot = typeof document === "undefined" ? null : document.getElementById("modal-root");

  return (
    <DownloadModalContext.Provider
      value={{
        open,
        // Bytes on their way, a plain download's or an update's.
        isDownloading: isDownloading || downloadingUpdates.length > 0,
        isCompleting: isCompleting || followUp.completing,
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
                text={asked?.name}
                warning={warning}
              />
            )}
            <AnimatePresence>
              {front && (
                <DownloadWidget
                  key="download-widget"
                  {...front}
                  {...transferReadouts(front)}
                  others={others}
                  onShow={setPicked}
                  collapsed={isCollapsed}
                  onToggleCollapse={toggleCollapse}
                  onCancel={() =>
                    front.id === PLAIN_DOWNLOAD ? cancelPlainDownload() : cancelUpdate(front.id)
                  }
                  onDismiss={() =>
                    front.id === PLAIN_DOWNLOAD ? dismissWidget() : dismissUpdate(front.id)
                  }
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
