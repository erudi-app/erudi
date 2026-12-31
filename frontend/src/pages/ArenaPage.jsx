import React, {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import { Plus, SquarePen } from "lucide-react";
import ArenaPanel from "../components/ArenaPanel";
import CommandNotice from "../components/CommandNotice";
import CommandPopups from "../components/CommandPopups";
import KbEmbeddingBanner from "../components/KbEmbeddingBanner";
import QuestionInput from "../components/QuestionInput";
import QueueNotice from "../components/QueueNotice";
import EngineFailureModal from "../components/modals/EngineFailureModal";
import { useDownloadModal } from "../contexts/DownloadModalContext";
import { finishCompacting, holdForCompacting } from "../shared/compactingConversations";
import { ARENA_DRAFT_KEY } from "../shared/composerDrafts";
import { useBackendReadyCount } from "../shared/hooks/useBackendReadyCount";
import useEveryPanelSettings from "../shared/hooks/useEveryPanelSettings";
import { installedModel } from "../shared/modelSuccessors";
import {
  MAX_PANELS,
  addPanel,
  dismissCleared,
  dismissEngineFailure,
  getArenaSnapshot,
  initArena,
  newComparison,
  rememberSetting,
  removePanel,
  returnLastArenaPrompt,
  sendArena,
  setArenaViewing,
  stopArena,
} from "../shared/turns/arenaStore";
import { engineVersion, subscribe as subscribeTurns } from "../shared/turns/turnStore";
import useArena from "../shared/turns/useArena";
import useStopOnEscape from "../shared/turns/useStopOnEscape";
import apiClient from "../services/api/client";
import { withCloudModels } from "../utils/cloudModels";
import { canAttachImages, maxImagesForModel } from "../utils/modelCapabilities";
import {
  COMMAND_SCOPES,
  commandsFor,
  commandsOutside,
  waitsForAnswer,
} from "../utils/slashCommands";
import { createLogger } from "../utils/logger";

const log = createLogger("ArenaPage");

// The slash commands the composer offers: each one runs for every panel.
// /export and /config global are not among them: typed here, they send
// nothing and a notice says why.
const COMMANDS = commandsFor(COMMAND_SCOPES.ARENA);
const NOT_HERE = commandsOutside(COMMAND_SCOPES.ARENA);
const COMMANDS_WHILE_ANSWERING = COMMANDS.filter((command) => !waitsForAnswer(command));
const UNAVAILABLE_WHILE_ANSWERING = [...COMMANDS.filter(waitsForAnswer), ...NOT_HERE];

// The least width a panel is readable at.
const PANEL_MIN_WIDTH = "20rem";
// The panels side by side (four on two rows), as many per row as fit at
// PANEL_MIN_WIDTH: the others go below, and the page scrolls down to them.
const gridColumns = (count) => {
  const perRow = count === 4 ? 2 : count;
  const share = `(100% - ${perRow - 1}rem) / ${perRow} - 1px`;
  return `repeat(auto-fit, minmax(min(100%, max(${PANEL_MIN_WIDTH}, ${share})), 1fr))`;
};

// The comparison lives in the Arena store (shared/turns/arenaStore.js), and
// each panel's side in its conversation: both survive leaving the page. The
// page keeps only the panel animations.
export default function ArenaPage() {
  const { t } = useTranslation();
  const {
    models,
    panels,
    running,
    waitingForApproval,
    keptTurns,
    engineFailure,
    sentSeq,
    notice,
    cleared,
  } = useArena();
  const backendReadyCount = useBackendReadyCount();
  const { completionCount } = useDownloadModal();
  // Whether the models were read since the page opened: the store's list may
  // hold one deleted meanwhile.
  const [modelsLoaded, setModelsLoaded] = useState(false);
  // What each panel's conversation gives the composer (`ArenaPanel`'s side),
  // by panel id.
  const [sideOf, setSideOf] = useState({});
  const onSide = useCallback(
    (panelId, side) => setSideOf((prev) => ({ ...prev, [panelId]: side })),
    []
  );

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
    withCloudModels(apiClient.get("/llms/local"))
      .then((available) => {
        initArena(available);
        setModelsLoaded(true);
      })
      .catch((err) => log.error("Failed to fetch the models", err));
    // Again when the installed models change under the page (a download, a step
    // of a model update).
  }, [backendReadyCount, completionCount]);

  // The square stops whatever the Arena runs or waits for, on every side.
  const busy = running || waitingForApproval;
  useStopOnEscape(busy, stopArena);

  const sides = useMemo(
    () => panels.map((panel) => sideOf[panel.id]).filter(Boolean),
    [panels, sideOf]
  );
  const ready =
    panels.length > 0 && sides.length === panels.length && sides.every((side) => side.ready);

  const handleAsk = (question, images = [], imagePaths = [], attachmentPaths = []) => {
    setCommandNotice(null);
    sides.forEach((side) => side.startTurn());
    sendArena({ question, images, imagePaths, attachments: attachmentPaths });
  };

  // The commands of the composer. One that acts opens its window once, for
  // every panel; /context shows each panel's usage in its own thread.
  const [openCommand, setOpenCommand] = useState(null);
  const [commandNotice, setCommandNotice] = useState(null);
  const [seenFailure, setSeenFailure] = useState(engineFailure);
  if (seenFailure !== engineFailure) {
    // The failure's dialog takes the screen and the keyboard.
    setSeenFailure(engineFailure);
    if (engineFailure) setOpenCommand(null);
  }
  // The panels the window is about are gone (a restart started them over).
  if (openCommand && sides.length < panels.length) setOpenCommand(null);
  const everyPanel = useEveryPanelSettings(sides);
  // +1 at each turn end, any conversation: the loaded model may have changed.
  const turnsEnded = useSyncExternalStore(subscribeTurns, engineVersion);
  const runCommand = (command) => {
    setCommandNotice(null);
    if (command.name === "context") {
      sides.forEach((side) => side.runCommand(command));
      return;
    }
    setOpenCommand(command);
  };
  const sayUnavailable = (command) =>
    setCommandNotice({
      tone: "info",
      text: NOT_HERE.some((other) => other.name === command.name)
        ? t(`arena:commands.${command.name}.unavailable`)
        : t("chat:commands.waitForAnswer", { command: command.name }),
    });
  const pickForEveryPanel = (model) =>
    sides
      .filter((side) => side.settings.values.llm_id !== model.id)
      .forEach((side) => side.pickModel(model));
  // One after the other: the engine summarizes for one conversation at a time
  // and refuses a second. Every panel is locked from the start, as a
  // conversation being summarized is. A panel removed meanwhile has nothing
  // left to do.
  const compactEveryPanel = async () => {
    holdForCompacting(sides.map((side) => side.conversationId));
    for (const side of sides) {
      if (getArenaSnapshot().panels.some((p) => p.conversationId === side.conversationId)) {
        await side.compact();
      } else {
        finishCompacting(side.conversationId);
      }
    }
  };
  const sideOfConversation = (id) => sides.find((side) => side.conversationId === id);
  const rememberMode = (id, mode) => {
    const panel = panels.find((p) => p.conversationId === id);
    if (panel) rememberSetting(panel.id, "permission_mode", mode);
  };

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

  const panelModels = panels.map((p) => installedModel(models, p.llmId));
  const clearedNotice = cleared ? { tone: "error", text: t("arena:cleared") } : null;

  return (
    <div className="relative flex h-full">
      <main
        className="flex-1 flex flex-col bg-[#071b18] relative overflow-auto custom-scroll"
        style={{ paddingBottom: "4rem" }}
      >
        <div
          data-testid="arena-panels"
          className="flex-1 p-8 grid content-start gap-4 w-full"
          style={{ gridTemplateColumns: gridColumns(panels.length) }}
        >
          {panels.map((panel, index) => (
            <ArenaPanel
              key={panel.id}
              panel={panel}
              position={index + 1}
              models={models}
              modelsLoaded={modelsLoaded}
              running={running}
              keptTurns={keptTurns}
              engineFailure={engineFailure}
              onSide={onSide}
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
        <div className="max-w-lg w-full mb-8 px-4 py-2 flex items-end gap-3">
          <div className="flex-1">
            <CommandNotice notice={clearedNotice} onDismiss={dismissCleared} />
            <CommandNotice notice={commandNotice} onDismiss={() => setCommandNotice(null)} />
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
              commands={running ? COMMANDS_WHILE_ANSWERING : COMMANDS}
              onCommand={runCommand}
              unavailableCommands={running ? UNAVAILABLE_WHILE_ANSWERING : NOT_HERE}
              onUnavailableCommand={sayUnavailable}
              maxImages={Math.min(...panelModels.map((model) => maxImagesForModel(model)))}
            />
          </div>

          {(sentSeq !== null || sides.some((side) => side.gone)) && (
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

      {/* The window of the command being run, for every panel. */}
      <CommandPopups
        command={openCommand}
        onClose={() => setOpenCommand(null)}
        settings={everyPanel}
        model={installedModel(models, everyPanel.values.llm_id)}
        models={models}
        onPickModel={pickForEveryPanel}
        modelLocked={running}
        unloadRefreshKey={`${turnsEnded}:${running}:${everyPanel.values.llm_id}`}
        onCompact={compactEveryPanel}
        conversations={sides.map((side, index) => ({
          id: side.conversationId,
          label: t("arena:panel.label", { position: index + 1, model: side.model?.name ?? "" }),
        }))}
        onPermissionsSettled={(id) => sideOfConversation(id)?.permissionsSettled()}
        onModePicked={rememberMode}
      />

      {/* A panel's turn failed for a reason the app can act on: one dialog,
          whatever the number of panels that failed for it. */}
      <EngineFailureModal notice={engineFailure} onDismiss={dismissEngineFailure} />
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
      className={`rounded-full transition-all duration-200 mb-2 ${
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
