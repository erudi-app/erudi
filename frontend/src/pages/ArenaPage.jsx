import React, { useCallback, useEffect, useRef, useState } from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import { Plus, SquarePen } from "lucide-react";
import ArenaPanel from "../components/ArenaPanel";
import CommandNotice from "../components/CommandNotice";
import KbEmbeddingBanner from "../components/KbEmbeddingBanner";
import QuestionInput from "../components/QuestionInput";
import QueueNotice from "../components/QueueNotice";
import apiClient from "../services/api/client";
import { ARENA_DRAFT_KEY } from "../shared/composerDrafts";
import { useBackendReadyCount } from "../shared/hooks/useBackendReadyCount";
import {
  MAX_PANELS,
  addPanel,
  dismissCleared,
  initArena,
  newComparison,
  removePanel,
  returnLastArenaPrompt,
  sendArena,
  setArenaViewing,
  stopArena,
} from "../shared/turns/arenaStore";
import useArena from "../shared/turns/useArena";
import useStopOnEscape from "../shared/turns/useStopOnEscape";
import { canAttachImages, maxImagesForModel } from "../utils/modelCapabilities";
import { hasMissingWeights } from "../utils/modelWeights";
import { createLogger } from "../utils/logger";

const log = createLogger("ArenaPage");

// The comparison lives in the Arena store (shared/turns/arenaStore.js), and
// each panel's side in its conversation: both survive leaving the page. The
// page keeps only the panel animations.
export default function ArenaPage() {
  const { t } = useTranslation();
  const { models, panels, running, waitingForApproval, startedTurns, sentSeq, notice, cleared } =
    useArena();
  const backendReadyCount = useBackendReadyCount();

  const [addButtonAnimating, setAddButtonAnimating] = useState(false);
  const [appearingIds, setAppearingIds] = useState(() => new Set());
  const [removingIds, setRemovingIds] = useState(() => new Set());

  // The short animation timers (add/remove a panel). Cleared on unmount: a
  // timer that fires after the page is gone would set state on an unmounted
  // tree (#532). A removal still animating is carried out at once instead.
  const animationTimersRef = useRef(new Set());
  const pendingRemovalsRef = useRef(new Set());
  const afterAnimation = useCallback((fn, ms) => {
    const id = setTimeout(() => {
      animationTimersRef.current.delete(id);
      fn();
    }, ms);
    animationTimersRef.current.add(id);
  }, []);

  useEffect(() => {
    const animationTimers = animationTimersRef.current;
    const pendingRemovals = pendingRemovalsRef.current;
    return () => {
      animationTimers.forEach((id) => clearTimeout(id));
      animationTimers.clear();
      pendingRemovals.forEach((panelId) => removePanel(panelId));
      pendingRemovals.clear();
    };
  }, []);

  // The Arena is shown: answers that ended out of sight are seen now, and ones
  // that end while it is shown are not announced.
  useEffect(() => {
    setArenaViewing(true);
    return () => setArenaViewing(false);
  }, []);

  useEffect(() => {
    apiClient
      .get("/llms/local")
      .then(initArena)
      .catch((err) => log.error("Failed to fetch the local models", err));
  }, [backendReadyCount]);

  // The square stops whatever the Arena runs or waits for, on every side.
  const busy = running || waitingForApproval;
  useStopOnEscape(busy, stopArena);

  const handleAsk = (question, images = [], imagePaths = [], attachmentPaths = []) =>
    sendArena({ question, images, imagePaths, attachments: attachmentPaths });

  const livePanels = panels.length - removingIds.size;

  const handleAddPanel = () => {
    if (running || panels.length >= MAX_PANELS) {
      return;
    }
    setAddButtonAnimating(true);
    afterAnimation(() => setAddButtonAnimating(false), 200);
    const panelId = addPanel();
    if (panelId === null) return;
    setAppearingIds((prev) => new Set(prev).add(panelId));
    afterAnimation(() => {
      setAppearingIds((prev) => {
        const next = new Set(prev);
        next.delete(panelId);
        return next;
      });
    }, 50);
  };

  const handleDeletePanel = (panelId) => {
    if (running || livePanels <= 1 || removingIds.has(panelId)) {
      return;
    }
    setRemovingIds((prev) => new Set(prev).add(panelId));
    pendingRemovalsRef.current.add(panelId);
    afterAnimation(() => {
      pendingRemovalsRef.current.delete(panelId);
      removePanel(panelId);
      setRemovingIds((prev) => {
        const next = new Set(prev);
        next.delete(panelId);
        return next;
      });
    }, 300);
  };

  let gridClass = "";
  if (panels.length === 1) {
    gridClass = "grid grid-cols-1 gap-4 w-full h-full";
  } else if (panels.length === 2) {
    gridClass = "grid grid-cols-2 gap-4 w-full";
  } else if (panels.length === 3) {
    gridClass = "grid grid-cols-3 gap-4 w-full";
  } else if (panels.length === 4) {
    gridClass = "grid grid-cols-2 grid-rows-2 gap-4 w-full";
  }

  const panelModels = panels.map((p) => models.find((m) => m.id === p.llmId));
  const ready =
    panels.length > 0 &&
    panels.every(
      (p, i) => p.conversationId && panelModels[i] && !hasMissingWeights(panelModels[i])
    );

  const clearedNotice = cleared ? { tone: "error", text: t("arena:cleared") } : null;

  return (
    <div className="relative flex h-full">
      <main
        className="flex-1 flex flex-col bg-[#071b18] relative overflow-auto custom-scroll"
        style={{ paddingBottom: "4rem" }}
      >
        <div className={`flex-1 p-8 ${gridClass}`}>
          {panels.map((panel) => (
            <ArenaPanel
              key={panel.id}
              panel={panel}
              models={models}
              running={running}
              keptTurns={startedTurns}
              sentSeq={sentSeq}
              removable={livePanels > 1 && !running}
              onRemove={() => handleDeletePanel(panel.id)}
              className={
                appearingIds.has(panel.id) || removingIds.has(panel.id)
                  ? "opacity-0 transform scale-95 translate-y-4"
                  : "opacity-100 transform scale-100 translate-y-0"
              }
            />
          ))}
        </div>
      </main>
      {/* Over the panels, beside the sidebar. */}
      <div className="absolute bottom-0 left-0 right-0 flex justify-center align-center z-30">
        <div className="max-w-lg w-full mb-8 px-4 py-2 flex items-center gap-3">
          <div className="flex-1">
            <CommandNotice notice={clearedNotice} onDismiss={dismissCleared} />
            <QueueNotice notice={notice} />
            {/* "KB present, embedding model missing" is a state, not a turn
                error (#594): shown when any selected panel model carries a
                Knowledge Base while the embedding model is off disk. */}
            <KbEmbeddingBanner active={panelModels.some((model) => model?.is_attached_to_kb)} />
            {/* Panels can run mixed models: attaching is allowed as soon as ANY
                selected panel model supports vision — the backend tells a
                text-only panel that the images were ignored (#133). While the
                Arena answers the send button is the square Stop (Escape too),
                and Enter queues the prompt; a card waiting for the user holds
                the next prompt, as in a conversation. */}
            <QuestionInput
              draftKey={ARENA_DRAFT_KEY}
              onSend={handleAsk}
              onStop={stopArena}
              answering={busy}
              sendBlockedReason={
                waitingForApproval && !running ? t("chat:composer.sendBlockedByApproval") : null
              }
              disabled={!ready}
              onRecallQueued={returnLastArenaPrompt}
              stopLabel={t("arena:composer.stop")}
              severalModels
              canAttachImages={panelModels.some((model) => canAttachImages(model))}
              maxImages={Math.min(...panelModels.map((model) => maxImagesForModel(model)))}
            />
          </div>

          {sentSeq !== null && (
            <RoundButton
              testId="arena-new-comparison"
              title={t("arena:controls.newComparison")}
              onClick={newComparison}
              disabled={running}
            >
              <SquarePen className="w-5 h-5 text-white relative z-10" strokeWidth={2} />
            </RoundButton>
          )}
          <RoundButton
            title={
              panels.length >= MAX_PANELS
                ? t("arena:controls.maxPanels", { max: MAX_PANELS })
                : t("arena:controls.addPanel")
            }
            onClick={handleAddPanel}
            disabled={panels.length >= MAX_PANELS || running}
            animating={addButtonAnimating}
          >
            <Plus className="w-6 h-6 text-white relative z-10" strokeWidth={2} />
          </RoundButton>
        </div>
      </div>
    </div>
  );
}

// The round glass buttons beside the composer.
function RoundButton({ title, onClick, disabled, animating = false, testId, children }) {
  return (
    <button
      type="button"
      data-testid={testId}
      aria-label={title}
      className={`rounded-full transition-all duration-200 -mb-1 ${
        disabled ? "opacity-50 cursor-not-allowed" : ""
      } ${animating ? "transform scale-110" : "transform scale-100"}`}
      onClick={onClick}
      disabled={disabled}
      title={title}
    >
      {/* Glassy effect container */}
      <div
        className={[
          "relative flex items-center justify-center w-10 h-10 rounded-full overflow-hidden",
          "border border-emerald-400/20",
          "bg-emerald-900/30 backdrop-blur-[10px] saturate-[1.3]",
          "shadow-[0_10px_30px_-6px_rgba(0,0,0,0.5),0_2px_6px_-1px_rgba(0,0,0,0.45)]",
        ].join(" ")}
      >
        {/* Frost overlays with emerald tint */}
        <div
          aria-hidden
          className="pointer-events-none absolute inset-0 rounded-full mix-blend-overlay"
          style={{
            background:
              "linear-gradient(180deg, rgba(16,185,129,0.12) 0%, rgba(16,185,129,0.06) 28%, rgba(16,185,129,0.02) 60%, rgba(16,185,129,0) 100%)",
          }}
        />
        <div
          aria-hidden
          className="pointer-events-none absolute inset-0 rounded-full"
          style={{
            boxShadow: "inset 0 1px 0 rgba(16,185,129,0.15), inset 0 -1px 0 rgba(16,185,129,0.08)",
          }}
        />

        {children}
      </div>
    </button>
  );
}

RoundButton.propTypes = {
  title: PropTypes.string.isRequired,
  onClick: PropTypes.func.isRequired,
  disabled: PropTypes.bool.isRequired,
  animating: PropTypes.bool,
  testId: PropTypes.string,
  children: PropTypes.node.isRequired,
};
