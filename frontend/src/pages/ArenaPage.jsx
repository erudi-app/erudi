import React, { useCallback, useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import Sidebar from "../components/Sidebar";
import GradientBox from "../components/GradientBox";
import QuestionInput from "../components/QuestionInput";
import { ARENA_DRAFT_KEY } from "../shared/composerDrafts";
import useArena from "../shared/turns/useArena";
import useStopOnEscape from "../shared/turns/useStopOnEscape";
import {
  MAX_PANELS,
  addPanel,
  initArena,
  regeneratePanel,
  removePanel,
  sendArena,
  setArenaViewing,
  setPanelModel,
  setPanelPrompt,
  setPanelSampling,
  stopArena,
  takeBackArena,
  takeQueuedArena,
  takeQueuedItem,
  takeReturnedArena,
} from "../shared/turns/arenaStore";
import { canAttachImages, maxImagesForModel } from "../utils/modelCapabilities";
import { FileText, Trash, Plus, Pencil, RotateCcw } from "lucide-react";
import HeaderBar from "../components/HeaderBar";
import CustomizePromptModal from "../components/modals/CustomizePromptModal";
import MarkdownRenderer from "../components/MarkdownRenderer";
import apiClient from "../services/api/client";
import { createLogger } from "../utils/logger";
import { baseName, getDisplayContent, isGenericFailure } from "../utils/messageContent";
import { withCuratedTurn } from "../utils/curatedTurns";
import { withNotices } from "../utils/answerNotices";
import KbEmbeddingBanner from "../components/KbEmbeddingBanner";

const log = createLogger("ArenaPage");

// The comparison lives in the Arena store (shared/turns/arenaStore.js): the
// panels, their messages, the comparison running and the Arena's own queue
// survive leaving the page. The page keeps only what is about its own display:
// the panel animations and the custom-prompt window.
export default function ArenaPage() {
  const { t } = useTranslation();
  const { models, panels, running, runningPanelId, queue, waiting, returned } = useArena();

  const [addButtonAnimating, setAddButtonAnimating] = useState(false);
  const [appearingIds, setAppearingIds] = useState(() => new Set());
  const [removingIds, setRemovingIds] = useState(() => new Set());
  const [promptPanelId, setPromptPanelId] = useState(null);
  const composerRef = useRef(null);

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

  // The Arena is shown: a comparison that ended out of sight is seen now, and
  // one that ends while it is shown is not announced.
  useEffect(() => {
    setArenaViewing(true);
    return () => setArenaViewing(false);
  }, []);

  useEffect(() => {
    apiClient
      .get("/llms/local")
      .then(initArena)
      .catch((err) => log.error("Failed to fetch the local models", err));
  }, []);

  // Prompts coming back into the composer (a stop with prompts queued, a take
  // back, a queued prompt clicked), in order, above what is typed.
  const restorePrompts = (prompts) => {
    if (prompts.length === 0) return;
    composerRef.current?.restore({
      text: prompts
        .map((prompt) => prompt.question)
        .filter((text) => text.trim() !== "")
        .join("\n\n"),
      images: prompts.flatMap((prompt) => prompt.images),
      imagePaths: prompts.flatMap((prompt) => prompt.imagePaths),
      attachments: prompts.flatMap((prompt) =>
        prompt.attachments.map((path) => ({ name: baseName(path), path }))
      ),
    });
  };

  // A comparison failed in every panel stopped the queue: its prompts come
  // back into the composer (now, or when the page is shown again).
  useEffect(() => {
    if (returned.length > 0) restorePrompts(takeReturnedArena());
    // restorePrompts reads only the composer's ref.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [returned]);

  // The square stops whatever the Arena runs or waits for: every panel keeps
  // its partial answer, the prompts still queued come back into the composer
  // and a regenerated answer waiting is cancelled; nothing is sent by itself.
  const busy = running || waiting;
  const handleStop = () => {
    const taken = takeQueuedArena();
    stopArena();
    restorePrompts(taken);
  };
  useStopOnEscape(busy, handleStop);

  const handleTakeBack = () => {
    const taken = takeBackArena();
    if (taken) restorePrompts(taken);
  };

  // A queued prompt clicked comes back into the composer; a regenerated
  // answer clicked is cancelled.
  const handleEditQueued = (itemId) => {
    const prompt = takeQueuedItem(itemId);
    if (prompt) restorePrompts([prompt]);
  };

  // Arrow Up in the empty composer brings back the last queued prompt.
  const recallLastQueued = () => {
    const last = [...queue].reverse().find((item) => item.kind === "prompt");
    if (!last) return false;
    handleEditQueued(last.id);
    return true;
  };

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

  const renderMessage = (panel, msg, idx) => {
    const isUser = msg.role === "user";
    const isError = msg.error === true;
    const isLast = idx === panel.messages.length - 1;
    // The prompt of the comparison running can be taken back (it is the
    // panel's last question, its answer below it).
    const canTakeBack =
      isUser && running && runningPanelId === null && idx === panel.messages.length - 2;
    // A finished panel regenerates its own last answer.
    const canRegenerate = !isUser && isLast && !running && !waiting;
    // Shown as a conversation shows it: the notes and a curated turn's
    // sentence in the interface language, a generic failure's headline
    // translated, the sentinel as a cross.
    const content = isUser
      ? msg.content
      : withCuratedTurn(withNotices(msg.content, msg.trace), msg.trace);
    const errorText = isError
      ? getDisplayContent(
          content,
          isGenericFailure(content, msg.trace) ? t("chat:errors.generationFailed") : undefined
        )
      : null;
    return (
      <div
        key={msg.key ?? idx}
        className={`group flex flex-col max-w-[90%] ${isUser ? "self-end items-end" : "self-start"}`}
      >
        <div
          className={`rounded-xl px-4 py-2 my-1 ${
            isUser ? "bg-emerald-900/40 text-white" : isError ? "text-red-400" : "text-white"
          }`}
        >
          {isUser || isError ? (
            // Attached images (this session only) render as thumbnails,
            // mirroring the conversation user bubble (#136 C).
            <div className="flex flex-col gap-2">
              {msg.images?.length > 0 && (
                <div className="flex flex-wrap gap-2">
                  {msg.images.map((src, i) => (
                    <img
                      key={i}
                      src={src}
                      alt={t("arena:panel.attachmentAlt", { index: i + 1 })}
                      className="max-h-48 rounded-lg border border-emerald-200/20"
                    />
                  ))}
                </div>
              )}
              {msg.attachmentNames?.length > 0 && (
                <div className="flex flex-wrap gap-2">
                  {msg.attachmentNames.map((name, i) => (
                    <span
                      key={`${name}-${i}`}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-200/20 px-2 py-0.5 text-xs text-white/80"
                    >
                      <FileText className="h-3.5 w-3.5 shrink-0" />
                      <span className="truncate max-w-[12rem]">{name}</span>
                    </span>
                  ))}
                </div>
              )}
              {(isError ? errorText : msg.content) && (
                <pre className="whitespace-pre-wrap font-sans">
                  {isError ? errorText : msg.content}
                </pre>
              )}
            </div>
          ) : msg.interrupted ? (
            // Stopped before its first word: said in place of the answer,
            // muted, never as an error.
            <span className="text-sm italic text-white/50">{t("chat:message.interrupted")}</span>
          ) : (
            <MarkdownRenderer content={content} />
          )}
        </div>
        {canTakeBack && (
          <button
            type="button"
            onClick={handleTakeBack}
            className="inline-flex items-center gap-1.5 px-2 py-0.5 text-xs text-white/60 hover:text-white opacity-0 group-hover:opacity-100 focus:opacity-100 transition"
          >
            <Pencil className="h-3.5 w-3.5" />
            {t("chat:message.takeBack")}
          </button>
        )}
        {canRegenerate && (
          <button
            type="button"
            onClick={() => regeneratePanel(panel.id)}
            className="inline-flex items-center gap-1.5 px-4 py-0.5 text-xs text-white/50 hover:text-white transition"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            {t("chat:message.regenerate")}
          </button>
        )}
      </div>
    );
  };

  const renderChatPanel = (panel) => (
    <GradientBox
      key={panel.id}
      className={`flex flex-col mx-2 min-w-[320px] h-[80vh] transition-all duration-300 ease-in-out ${
        appearingIds.has(panel.id) || removingIds.has(panel.id)
          ? "opacity-0 transform scale-95 translate-y-4"
          : "opacity-100 transform scale-100 translate-y-0"
      }`}
    >
      <div className="flex items-start justify-between pb-2 gap-2">
        <div className="flex-1 min-w-0">
          <HeaderBar
            initialTemperature={panel.temperature}
            initialTopP={panel.topP}
            // #218: settings take effect at send time. Slider edits flow
            // straight into the panel state via onLiveChange, so the displayed
            // value is the value the next run sends - no silent Apply divergence.
            onLiveChange={(s) => setPanelSampling(panel.id, s)}
            onApply={(s) => setPanelSampling(panel.id, s)}
            onCustomizePrompt={() => setPromptPanelId(panel.id)}
            disabled={running}
            models={models}
            currentModel={panel.selectedModel}
            onModelChange={(m) => setPanelModel(panel.id, m)}
          />
        </div>
        <div className="flex items-center pt-3 flex-shrink-0">
          <button
            className={`p-1 ${
              livePanels <= 1 || running
                ? "text-gray-600 cursor-not-allowed opacity-50"
                : "text-gray-400 hover:text-gray-200 cursor-pointer"
            }`}
            onClick={() => handleDeletePanel(panel.id)}
            disabled={livePanels <= 1 || running}
            title={livePanels <= 1 ? t("arena:panel.deleteLast") : t("arena:panel.delete")}
          >
            <Trash className="w-5 h-5 mt-2" />
          </button>
        </div>
      </div>
      <div
        className="flex-1 min-h-0 overflow-y-auto flex flex-col gap-2 pb-6 custom-scroll"
        style={{
          scrollbarWidth: "none",
          msOverflowStyle: "none",
        }}
      >
        <style>
          {`
            .custom-scroll::-webkit-scrollbar {
              display: none;
            }
          `}
        </style>
        {panel.messages.map((msg, idx) => renderMessage(panel, msg, idx))}
      </div>
    </GradientBox>
  );

  const queuedLabel = (item) =>
    item.kind === "regenerate"
      ? t("arena:queue.regenerate", { model: item.model })
      : item.question.trim() ||
        [
          ...item.attachmentNames,
          ...(item.images.length > 0 ? [t("chat:message.imagePlaceholder")] : []),
        ].join(", ");

  return (
    <div className="flex h-screen">
      <Sidebar />
      <main
        className="flex-1 flex flex-col bg-[#071b18] relative overflow-auto custom-scroll"
        style={{ paddingBottom: "4rem" }}
      >
        <div className={`flex-1 p-8 ${gridClass}`}>{panels.map(renderChatPanel)}</div>
      </main>
      <div className="fixed bottom-0 left-0 right-0 flex justify-center align-center z-30">
        <div className="max-w-lg w-full mb-8 px-4 py-2 flex items-center gap-3">
          <div className="flex-1">
            {/* The Arena's own queue: what waits, and for what (the
                comparison running, or a conversation's answer). A prompt
                clicked comes back into the composer. */}
            {waiting && (
              <div
                role="status"
                className="mb-2 rounded-xl border border-white/10 bg-black/40 px-3 py-2 text-xs text-white/70"
              >
                <p>{running ? t("arena:queue.queuedHere") : t("arena:queue.queuedBehind")}</p>
                {queue.length > 0 && (
                  <ul className="mt-1 flex flex-col gap-0.5">
                    {queue.map((item) => (
                      <li key={item.id}>
                        <button
                          type="button"
                          title={
                            item.kind === "regenerate"
                              ? t("arena:queue.cancelHint")
                              : t("arena:queue.editHint")
                          }
                          onClick={() => handleEditQueued(item.id)}
                          className="w-full truncate text-left text-white/50 hover:text-white"
                        >
                          {queuedLabel(item)}
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}
            {/* "KB present, embedding model missing" is a state, not a turn
                error (#594): shown when any selected panel model carries a
                Knowledge Base while the embedding model is off disk. */}
            <KbEmbeddingBanner
              active={panels.some(
                (p) => models.find((m) => m.name === p.selectedModel)?.is_attached_to_kb
              )}
            />
            {/* Panels can run mixed models: attaching is allowed as soon as ANY
                selected panel model supports vision — the backend safety net
                (#133) strips images per model for the text-only panels. While
                a comparison runs the send button is the square Stop (Escape
                too), and Enter queues the prompt. */}
            <QuestionInput
              ref={composerRef}
              draftKey={ARENA_DRAFT_KEY}
              onSend={handleAsk}
              onStop={handleStop}
              answering={busy}
              onRecallQueued={recallLastQueued}
              stopLabel={t("arena:composer.stop")}
              severalModels
              canAttachImages={panels.some((p) =>
                canAttachImages(models.find((m) => m.name === p.selectedModel))
              )}
              maxImages={Math.min(
                ...panels.map((p) =>
                  maxImagesForModel(models.find((m) => m.name === p.selectedModel))
                )
              )}
            />
          </div>

          {/* Add Panel Button */}
          <button
            className={`rounded-full transition-all duration-200 -mb-1 ${
              panels.length >= MAX_PANELS || running ? "opacity-50 cursor-not-allowed" : ""
            } ${addButtonAnimating ? "transform scale-110" : "transform scale-100"}`}
            onClick={handleAddPanel}
            disabled={panels.length >= MAX_PANELS || running}
            title={
              panels.length >= MAX_PANELS
                ? t("arena:controls.maxPanels", { max: MAX_PANELS })
                : t("arena:controls.addPanel")
            }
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
                  boxShadow:
                    "inset 0 1px 0 rgba(16,185,129,0.15), inset 0 -1px 0 rgba(16,185,129,0.08)",
                }}
              />

              {/* Plus icon from Lucide */}
              <Plus className="w-6 h-6 text-white relative z-10" strokeWidth={2} />
            </div>
          </button>
        </div>
      </div>

      {/* The custom-prompt window, at top level for the z-index stacking */}
      {panels.map(
        (panel) =>
          promptPanelId === panel.id && (
            <CustomizePromptModal
              key={`modal-${panel.id}`}
              isOpen
              onClose={() => setPromptPanelId(null)}
              customPrompt={panel.customPrompt}
              onSave={(newPrompt) => setPanelPrompt(panel.id, newPrompt)}
            />
          )
      )}
    </div>
  );
}
