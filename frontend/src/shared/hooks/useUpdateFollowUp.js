import { useCallback, useEffect, useRef, useState } from "react";
import { API_BASE_URL } from "../../config/api";
import { tracedFetch } from "../../services/api/client";
import { cancelDownloadJob, recordFailedDownload } from "../../services/downloadJobs";
import { createLogger } from "../../utils/logger";
import { UPDATE_STAGE, isUpdateOver, updateStage } from "../../utils/modelUpdate";
import { rememberSuccessor } from "../modelSuccessors";

const log = createLogger("ModelUpdate");

const STORAGE_KEY = "erudi.modelUpdates";
const POLL_INTERVAL_MS = 2000;
// A backend that does not answer is asked again after 2 s, then 4, 8, 15, 15...
const MAX_RETRY_MS = 15_000;
// The files are all there and the job still runs: past this, the user is told
// that it drags on (#315).
const STALL_MS = 3 * 60_000;
// How long what ended as asked stays: two models to read in its sentence.
const UPDATED_DISMISS_MS = 6000;
const CANCELLED_DISMISS_MS = 2500;

// The updates not over yet, kept across a window reload. Clear All Data clears
// them with the jobs they name.
function readRecords() {
  try {
    const records = JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? "[]");
    return Array.isArray(records) ? records.filter((info) => info?.jobId) : [];
  } catch {
    // No storage, or not ours to read: the updates go on, a reload forgets them.
    return [];
  }
}

function writeRecords(records) {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(records));
  } catch {
    // Same: only a reload loses sight of the update.
  }
}

const forget = (jobId) => writeRecords(readRecords().filter((info) => info.jobId !== jobId));
const remember = (info) =>
  writeRecords([...readRecords().filter(({ jobId }) => jobId !== info.jobId), info]);

const isGoingOn = ({ stage }) => stage === null || !isUpdateOver(stage);
const isDownloading = ({ stage }) => stage === UPDATE_STAGE.DOWNLOADING;

/**
 * Follows the updates of installed models from their start to their end: the
 * download, the move of the conversations, then the deletion of the old model,
 * which waits for the answers under way, however long they take. Only the
 * backend's answers move an update from one step to the next: a poll without an
 * answer, or a cancel that could not be sent, changes nothing and is tried
 * again, and the next start finishes what a quit interrupted.
 *
 * An update is `{jobId, oldId, oldName, newName, keepOld, moves}` (`moves`:
 * conversations use the old model, an assistant's included). `start(info, job)` follows
 * one, across window reloads. `updates` holds them, in the order they started,
 * until dismissed, each with:
 *
 * - `stage`: `UPDATE_STAGE`; null: found after a reload, not asked yet;
 * - while it downloads: `status`, `progress`, `timeLeft`, `totalBytes` of the
 *   job, `stalled`, and `cancelError`, the sentence of a cancel that failed;
 * - once it stopped: `status`, `errorCode` (`UPDATE_ERROR_KEYS`), `message`
 *   (a failed download's sentence) and `stoppedAt`;
 * - `hidden`: dismissed while it goes on; its next step shows again.
 *
 * `cancel(jobId)` resolves once the download is over, or the cancel failed;
 * `completing` while it waits for a download being installed.
 * `onModelsChanged` runs each time a step changed the installed models or what
 * uses them, `onStopped` when one waits for the user.
 */
export default function useUpdateFollowUp({ onModelsChanged, onStopped }) {
  const [updates, setUpdates] = useState(() =>
    readRecords().map((info) => ({ ...info, stage: null }))
  );
  const [completing, setCompleting] = useState(false);
  const entriesRef = useRef(null);
  if (entriesRef.current === null) {
    entriesRef.current = new Map(updates.map((entry) => [entry.jobId, entry]));
  }
  const timersRef = useRef(new Set());
  const handlersRef = useRef({ onModelsChanged, onStopped });
  useEffect(() => {
    handlersRef.current = { onModelsChanged, onStopped };
  });
  useEffect(() => {
    const timers = timersRef.current;
    return () => timers.forEach(clearTimeout);
  }, []);
  const later = useCallback((run, delayMs) => {
    timersRef.current.add(setTimeout(run, delayMs));
  }, []);

  const publish = useCallback(() => setUpdates([...entriesRef.current.values()]), []);
  const put = useCallback(
    (entry) => {
      entriesRef.current.set(entry.jobId, entry);
      publish();
    },
    [publish]
  );
  const remove = useCallback(
    (jobId) => {
      if (entriesRef.current.delete(jobId)) publish();
    },
    [publish]
  );

  const dismiss = useCallback(
    (jobId) => {
      const entry = entriesRef.current.get(jobId);
      if (entry && isGoingOn(entry)) put({ ...entry, hidden: true });
      else remove(jobId);
    },
    [put, remove]
  );

  const clearEnded = useCallback(() => {
    for (const entry of [...entriesRef.current.values()]) {
      if (!isGoingOn(entry)) remove(entry.jobId);
    }
  }, [remove]);

  // What the backend says of the job, into its update.
  const take = useCallback(
    (info, job) => {
      const { jobId, oldId, oldName, newName, keepOld, moves } = info;
      const known = { jobId, oldId, oldName, newName, keepOld, moves };
      const before = entriesRef.current.get(jobId);
      // A late answer never reopens an update that is over.
      if (before && !isGoingOn(before)) return;
      const stage = updateStage(job);
      if (stage === UPDATE_STAGE.DOWNLOADING) {
        const progress = job.progress ?? 0;
        const fullSince = progress >= 100 ? (before?.fullSince ?? Date.now()) : null;
        const stalled = fullSince !== null && Date.now() - fullSince >= STALL_MS;
        put({
          ...known,
          stage,
          status: job.status,
          progress,
          timeLeft: job.time_left ?? null,
          totalBytes: job.total_bytes ?? 0,
          fullSince,
          stalled,
          stoppedAt: stalled ? (before?.stoppedAt ?? Date.now()) : null,
          cancelError: before?.cancelError ?? null,
          hidden: before?.hidden === true && before.stalled === stalled,
        });
        if (stalled && !before?.stalled) {
          log.error(`Download job ${jobId} stuck at 100% in status "${job.status}"; still asking`);
          handlersRef.current.onStopped();
        }
        return;
      }
      if (before?.stage === stage) return;

      const errorCode = job.update?.error_code ?? null;
      const entry = { ...known, stage, status: job.status, errorCode, stoppedAt: null };
      if (isUpdateOver(stage)) forget(jobId);
      if (stage === UPDATE_STAGE.DOWNLOAD_ENDED) {
        if (job.status === "cancelled") {
          later(() => remove(jobId), CANCELLED_DISMISS_MS);
        } else {
          entry.message = recordFailedDownload(jobId, job, log);
          entry.stoppedAt = Date.now();
        }
      } else if (errorCode) {
        log.warn(`Update of model ${oldId} (job ${jobId}) stopped: ${errorCode}`);
        entry.stoppedAt = Date.now();
      }
      put(entry);
      if (entry.stoppedAt) handlersRef.current.onStopped();
      if (stage === UPDATE_STAGE.DOWNLOAD_ENDED) return;

      const moved = stage !== UPDATE_STAGE.MOVING && stage !== UPDATE_STAGE.NOT_APPLIED;
      if (moved && !keepOld) rememberSuccessor({ id: oldId, name: oldName }, job.local_model_id);
      handlersRef.current.onModelsChanged();
      if (stage === UPDATE_STAGE.UPDATED) {
        later(() => remove(jobId), UPDATED_DISMISS_MS);
        // With the old model kept, the update is over at the move, and the
        // cards that waited under it are refused right after: read once more.
        if (keepOld) later(() => handlersRef.current.onModelsChanged(), POLL_INTERVAL_MS);
      }
    },
    [put, remove, later]
  );

  // The requests under way, and since when a backend is silent, by job.
  const askingRef = useRef(new Map());
  const silentRef = useRef(new Map());
  const askOnce = useCallback(
    async (info) => {
      const { jobId, oldId } = info;
      try {
        const res = await tracedFetch(`${API_BASE_URL}/llms/downloads/${jobId}/status`, {
          silentFailure: true,
        });
        if (!res.ok && res.status !== 404) throw new Error(`HTTP ${res.status}`);
        const job = res.ok ? await res.json() : null;
        silentRef.current.delete(jobId);
        if (!entriesRef.current.has(jobId)) return;
        // `old_llm_id` is null once the old model is deleted.
        if (job?.update && (job.update.old_llm_id ?? oldId) === oldId) {
          take(info, job);
        } else {
          // The job is gone, or its id is another's: nothing left to follow.
          forget(jobId);
          remove(jobId);
          handlersRef.current.onModelsChanged();
        }
      } catch (error) {
        const tries = (silentRef.current.get(jobId)?.tries ?? 0) + 1;
        const delay = Math.min(POLL_INTERVAL_MS * 2 ** (tries - 1), MAX_RETRY_MS);
        silentRef.current.set(jobId, { tries, nextAt: Date.now() + delay });
        // Said once per silence, not at every try.
        if (tries === 1) log.warn(`Update job ${jobId} could not be read; asking again`, error);
      }
    },
    [take, remove]
  );
  // One request at a time per job: whoever asks meanwhile waits for it.
  const ask = useCallback(
    (info) => {
      const asking = askingRef.current;
      if (!asking.has(info.jobId)) {
        asking.set(
          info.jobId,
          askOnce(info).finally(() => asking.delete(info.jobId))
        );
      }
      return asking.get(info.jobId);
    },
    [askOnce]
  );

  const goingOn = updates.some(isGoingOn);
  useEffect(() => {
    if (!goingOn) return undefined;
    const tick = () => {
      for (const entry of entriesRef.current.values()) {
        const silence = silentRef.current.get(entry.jobId);
        if (isGoingOn(entry) && !(silence && Date.now() < silence.nextAt)) ask(entry);
      }
    };
    // At once: a reload shows where the update is, not a gap.
    tick();
    const timer = setInterval(tick, POLL_INTERVAL_MS);
    return () => clearInterval(timer);
  }, [goingOn, ask]);

  const start = useCallback(
    (info, job) => {
      remember(info);
      take(info, job);
    },
    [take]
  );

  const cancel = useCallback(
    async (jobId) => {
      const say = (cancelError) => {
        const entry = entriesRef.current.get(jobId);
        if (entry) put({ ...entry, cancelError });
      };
      say(null);
      const { outcome, message } = await cancelDownloadJob(jobId, log);
      const entry = entriesRef.current.get(jobId);
      if (!entry) return;
      if (outcome === "cancelled") {
        take(entry, { status: "cancelled" });
      } else if (outcome === "failed") {
        say(message);
      } else {
        // Nothing was cancelled: the job ended between two polls, or it is
        // being installed. The engine switch restarts the backend right after
        // this resolves, so it waits for the download's end, or for the stall.
        setCompleting(true);
        const giveUpAt = Date.now() + STALL_MS;
        await ask(entry);
        while (isDownloading(entriesRef.current.get(jobId) ?? {}) && Date.now() < giveUpAt) {
          await new Promise((resolve) => later(resolve, POLL_INTERVAL_MS));
        }
        setCompleting(false);
      }
    },
    [ask, take, put, later]
  );

  return { updates, completing, start, cancel, dismiss, clearEnded };
}
