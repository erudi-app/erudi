import { useCallback, useEffect, useRef, useState } from "react";
import { API_BASE_URL } from "../../config/api";
import { tracedFetch } from "../../services/api/client";
import { createLogger } from "../../utils/logger";
import { UPDATE_STAGE, isUpdateOver, updateStage } from "../../utils/modelUpdate";
import { rememberSuccessor } from "../modelSuccessors";

const log = createLogger("ModelUpdate");

const STORAGE_KEY = "erudi.modelUpdates";
const POLL_INTERVAL_MS = 2000;
// How long "Update complete" stays: two models to read in its sentence.
const UPDATED_DISMISS_MS = 6000;

// The updates not over yet, kept across a window reload. Clear All Data clears
// them with the jobs they name.
function readRecords() {
  try {
    const records = JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? "[]");
    return Array.isArray(records) ? records : [];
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

/**
 * Follows the updates of installed models once their download is over: the move
 * of the conversations, then the deletion of the old model, which waits for
 * the answers under way, however long they take. A backend that does not
 * answer is asked again: the next start finishes what a quit interrupted.
 *
 * An update is `{jobId, oldId, oldName, newName, keepOld, moves}` (`moves`:
 * conversations or assistants use the old model); `updates` holds them with
 * their `stage` (`UPDATE_STAGE`; null: found after a reload, not asked yet) and
 * `errorCode`, until dismissed. `remember` keeps one across a reload from its
 * start, `forget` drops it, `follow(info, job)` takes it from the end of its
 * download.
 *
 * `onDownload(info, job)` is given an update a reload left in its download, or
 * whose download failed while no window was there to say so. `onModelsChanged`
 * runs each time a step changed the installed models or what uses them,
 * `onStopped` when an update stops before its end.
 */
export default function useUpdateFollowUp({ onDownload, onModelsChanged, onStopped }) {
  const [updates, setUpdates] = useState(() =>
    readRecords().map((info) => ({ ...info, stage: null }))
  );
  const entriesRef = useRef(null);
  if (entriesRef.current === null) {
    entriesRef.current = new Map(updates.map((entry) => [entry.jobId, entry]));
  }
  const timersRef = useRef(new Set());
  const handlersRef = useRef({ onDownload, onModelsChanged, onStopped });
  useEffect(() => {
    handlersRef.current = { onDownload, onModelsChanged, onStopped };
  });
  useEffect(() => {
    const timers = timersRef.current;
    return () => timers.forEach(clearTimeout);
  }, []);

  const publish = useCallback(() => setUpdates([...entriesRef.current.values()]), []);

  const dismiss = useCallback(
    (jobId) => {
      entriesRef.current.delete(jobId);
      publish();
    },
    [publish]
  );

  const remember = useCallback((info) => {
    writeRecords([...readRecords().filter(({ jobId }) => jobId !== info.jobId), info]);
  }, []);

  const follow = useCallback(
    (info, job) => {
      const { jobId, oldId, oldName, keepOld } = info;
      const stage = updateStage(job);
      if (stage === UPDATE_STAGE.DOWNLOADING || stage === UPDATE_STAGE.DOWNLOAD_ENDED) {
        dismiss(jobId);
        if (job.status === "cancelled") forget(jobId);
        else handlersRef.current.onDownload(info, job);
        return;
      }
      if (entriesRef.current.get(jobId)?.stage === stage) return;
      const moved = stage !== UPDATE_STAGE.MOVING && stage !== UPDATE_STAGE.NOT_APPLIED;
      if (moved && !keepOld) rememberSuccessor({ id: oldId, name: oldName }, job.local_model_id);
      const errorCode = job.update.error_code ?? null;
      if (errorCode) {
        log.warn(`Update of model ${oldId} (job ${jobId}) stopped: ${errorCode}`);
        handlersRef.current.onStopped();
      }
      if (isUpdateOver(stage)) forget(jobId);
      entriesRef.current.set(jobId, { ...info, stage, errorCode });
      publish();
      if (stage === UPDATE_STAGE.UPDATED) {
        timersRef.current.add(setTimeout(() => dismiss(jobId), UPDATED_DISMISS_MS));
      }
      handlersRef.current.onModelsChanged();
    },
    [dismiss, publish]
  );

  const unanswered = useRef(new Set());
  const ask = useCallback(
    async (info) => {
      const { jobId } = info;
      try {
        const res = await tracedFetch(`${API_BASE_URL}/llms/downloads/${jobId}/status`);
        if (!entriesRef.current.has(jobId)) return;
        if (!res.ok && res.status !== 404) throw new Error(`HTTP ${res.status}`);
        const job = res.ok ? await res.json() : null;
        if (!entriesRef.current.has(jobId)) return;
        unanswered.current.delete(jobId);
        if (job?.update) {
          follow(info, job);
        } else {
          // The job is gone: nothing left to follow.
          forget(jobId);
          dismiss(jobId);
          handlersRef.current.onModelsChanged();
        }
      } catch (error) {
        // Said once per silence, not at every tick.
        if (!unanswered.current.has(jobId)) {
          unanswered.current.add(jobId);
          log.warn(`Update job ${jobId} could not be read; asking again`, error);
        }
      }
    },
    [follow, dismiss]
  );

  const goingOn = updates.some(({ stage }) => stage === null || !isUpdateOver(stage));
  useEffect(() => {
    if (!goingOn) return undefined;
    const asking = new Set();
    const tick = () => {
      for (const info of entriesRef.current.values()) {
        const { jobId, stage } = info;
        if ((stage !== null && isUpdateOver(stage)) || asking.has(jobId)) continue;
        asking.add(jobId);
        ask(info).finally(() => asking.delete(jobId));
      }
    };
    // At once: a reload shows where the update is, not a gap.
    tick();
    const timer = setInterval(tick, POLL_INTERVAL_MS);
    return () => clearInterval(timer);
  }, [goingOn, ask]);

  return { updates, remember, forget, follow, dismiss };
}
