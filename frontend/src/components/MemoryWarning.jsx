import React, { useCallback, useEffect, useRef, useSyncExternalStore } from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import { TriangleExclamationPoint } from "lucide-react";
import FreeGraphicsCardButton from "./FreeGraphicsCardButton";
import apiClient from "../services/api/client";
import { isEngineBusy, subscribeEngineSlot } from "../shared/turns/engineSlot";
import { clearMemoryWarning } from "../shared/turns/turnStore";
import { formatBytes } from "../utils/formatBytes";
import { createLogger } from "../utils/logger";

const log = createLogger("MemoryWarning");

// The amber memory warning's copy, by the `reason` the backend sends.
const MEMORY_WARNING_KEYS = {
  bound: "chat:memoryWarning.bound",
  pressure: "chat:memoryWarning.pressure",
  pressure_external: "chat:memoryWarning.pressureExternal",
  gpu_contention: "chat:memoryWarning.gpuContention",
};
// While the `gpu_contention` notice shows, the cached contention state is
// polled at this pace (the backend samples it every 10 s too).
const GPU_CONTENTION_STATUS_PATH = "/hardware/gpu_contention/status";
const GPU_CONTENTION_POLL_MS = 10_000;

/**
 * Amber memory warning, by reason, one at a time (the backend's
 * precedence: a brake notice, then `gpu_contention`, then
 * `bound`): the computer's memory bounds this conversation and
 * even after auto-compaction the next request nearly fills that
 * bound (`bound`); the computer is under memory pressure and the
 * conversation will be summarized sooner (`pressure`); the
 * pressure comes from other apps (`pressure_external`); or
 * another app is taking the graphics card's memory and answers
 * are slower (`gpu_contention`, shown from the turn's start
 * when the contention is already known, polled away once it
 * ends, and carrying "Free the graphics card", which unloads the
 * conversation's model when the user asks, never on its own). An
 * unknown reason shows nothing. Same amber vocabulary as the
 * DragDropArea rejection toast.
 *
 * `id` is the conversation, `warning` its turn store's, `llmId` its model.
 * A memory warning is a statement about ONE conversation on THIS machine right
 * now: leaving the conversation clears it, so coming back never shows a stale
 * one, and so does picking another model for it (the graphics card notice's
 * action would name a model that is not loaded).
 */
export default function MemoryWarning({ id, warning, llmId, disabled = false, onFreed }) {
  const { t } = useTranslation();
  // Whether ANY turn holds the engine (this conversation, another one, the
  // Arena): what gates "Free the graphics card" and pauses the contention poll.
  const engineBusy = useSyncExternalStore(subscribeEngineSlot, isEngineBusy);

  useEffect(() => () => clearMemoryWarning(id), [id]);
  // The first model read for a conversation is not a change.
  const seenLlmRef = useRef(null);
  useEffect(() => {
    const seen = seenLlmRef.current;
    seenLlmRef.current = { id, llmId };
    if (seen?.id === id && (seen.llmId ?? null) !== null && seen.llmId !== llmId) {
      clearMemoryWarning(id);
    }
  }, [id, llmId]);

  // The `gpu_contention` notice says another app is taking the graphics card
  // NOW: while it shows, the cached contention state is polled about every
  // 10 s (a setTimeout chain), and the notice drops once the contention
  // ended (`active === false`; `null`, no reading, is not an end). The chain
  // pauses while the engine is busy (any conversation, the Arena) -- a turn's
  // end re-evaluates the notice -- and a failed poll keeps the notice. The
  // clear touches a gpu_contention notice only, never a warning of another
  // reason that replaced it meanwhile.
  const contentionShown = warning?.reason === "gpu_contention";
  // The contention notice goes: the contention ended, or the user freed the
  // graphics card (the notice's action unloaded the model; the next message
  // shows the reload state).
  const dropContentionNotice = useCallback(() => {
    clearMemoryWarning(id, { reason: "gpu_contention" });
  }, [id]);
  const cardFreed = useCallback(() => {
    dropContentionNotice();
    onFreed?.();
  }, [dropContentionNotice, onFreed]);
  useEffect(() => {
    if (!contentionShown) return undefined;
    let cancelled = false;
    let warned = false;
    let timer = null;
    const poll = async () => {
      if (!isEngineBusy()) {
        try {
          const status = await apiClient.get(GPU_CONTENTION_STATUS_PATH, { silentFailure: true });
          if (cancelled) return;
          if (status?.active === false) {
            dropContentionNotice();
            return;
          }
        } catch (error) {
          // The notice stays: a contention that cannot be read is not over.
          // Said once per notice, not at every tick.
          if (!warned) {
            warned = true;
            log.warn("GPU contention status poll failed", error);
          }
        }
      }
      if (!cancelled) {
        timer = setTimeout(poll, GPU_CONTENTION_POLL_MS);
      }
    };
    timer = setTimeout(poll, GPU_CONTENTION_POLL_MS);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [contentionShown, dropContentionNotice]);

  if (!warning || !Object.hasOwn(MEMORY_WARNING_KEYS, warning.reason)) {
    return null;
  }
  return (
    <div
      role="alert"
      className="mb-3 flex flex-wrap items-center gap-2 px-3 py-2 rounded-lg bg-amber-500/15 border border-amber-500/30 text-amber-200 text-xs"
    >
      <TriangleExclamationPoint className="w-4 h-4 flex-shrink-0" />
      <span className="flex-1 min-w-0">
        {t(MEMORY_WARNING_KEYS[warning.reason], {
          size: formatBytes(warning.footprintBytes) ?? "?",
        })}
      </span>
      {warning.reason === "gpu_contention" && (
        <FreeGraphicsCardButton
          llmId={llmId}
          // Unloading answers 409 while the engine is busy — any
          // conversation's turn, not just this one's (a busy engine
          // elsewhere, the Arena's run, still answers the 409 copy).
          disabled={engineBusy || disabled}
          onFreed={cardFreed}
        />
      )}
    </div>
  );
}

MemoryWarning.propTypes = {
  id: PropTypes.oneOfType([PropTypes.string, PropTypes.number]).isRequired,
  warning: PropTypes.shape({ reason: PropTypes.string, footprintBytes: PropTypes.number }),
  llmId: PropTypes.number,
  disabled: PropTypes.bool,
  onFreed: PropTypes.func,
};
