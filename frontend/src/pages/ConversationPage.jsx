import React, { useEffect, useState } from "react";
import { useParams, useNavigate } from "react-router-dom";
import { useTranslation } from "react-i18next";
import { FolderX } from "lucide-react";
import QuestionInput from "../components/QuestionInput";
import { isKbAssistant } from "../utils/modelWeights";
import ConversationHeader from "../components/ConversationHeader";
import { exportConversation } from "../utils/conversationExport";
import ConversationNotices from "../components/ConversationNotices";
import ConversationThread from "../components/ConversationThread";
import CommandRows from "../components/CommandRows";
import useConversationCommands from "../shared/turns/useConversationCommands";
import useConversationThread from "../shared/turns/useConversationThread";
import useThreadGestures from "../shared/turns/useThreadGestures";
import useFollowBottom from "../shared/hooks/useFollowBottom";
import useStopOnEscape from "../shared/turns/useStopOnEscape";
import {
  clearEngineFailure,
  returnLastQueued,
  returnQueued,
  send as sendTurn,
  setViewing,
  stop as stopTurn,
  stopApproval,
} from "../shared/turns/turnStore";
import CommandPopups from "../components/CommandPopups";
import QueueNotice from "../components/QueueNotice";
import JumpToBottomButton from "../components/JumpToBottomButton";
import KbEmbeddingBanner from "../components/KbEmbeddingBanner";
import EngineFailureModal from "../components/modals/EngineFailureModal";
import ErrorModal from "../components/modals/ErrorModal";
import { API_BASE_URL } from "../config/api.js";
import { tracedFetch } from "../services/api/client";
import { createLogger } from "../utils/logger";
import { HOME_PATH } from "../utils/routes";
import { withCloudModels } from "../utils/cloudModels";
import { canAttachImages, maxImagesForModel } from "../utils/modelCapabilities";
import { COMMAND_SCOPES, commandsFor, waitsForAnswer } from "../utils/slashCommands";
import useConversationSettings from "../shared/hooks/useConversationSettings";
import { useBackendReadyCount } from "../shared/hooks/useBackendReadyCount";
import { useDownloadModal } from "../contexts/DownloadModalContext";
import { failureForLog, requestErrorText } from "../utils/apiErrors";

const log = createLogger("ConversationPage");

// The slash commands a conversation offers, in the composer and its "+" menu.
const COMMANDS = commandsFor(COMMAND_SCOPES.CONVERSATION);
// What the header's settings icon runs: the settings window.
const CONFIG_COMMAND = { name: "config", arg: null };
// What the "+" menu leaves out: export on an ephemeral conversation.
const EPHEMERAL_PLUS_MENU_HIDDEN = ["export"];
const NOTHING_HIDDEN = [];
// What the composer's drop-up offers while this conversation answers.
const COMMANDS_WHILE_ANSWERING = COMMANDS.filter((command) => !waitsForAnswer(command));
const COMMANDS_GATED_WHILE_ANSWERING = COMMANDS.filter(waitsForAnswer);

export default function ConversationPage() {
  const { t } = useTranslation();
  const { id } = useParams();
  const navigate = useNavigate();

  const [models, setModels] = useState([]);
  // The models list and the conversation load independently; the orphan
  // check below only fires once each has resolved, so the "missing model"
  // state never flashes during the initial load.
  const [modelsLoaded, setModelsLoaded] = useState(false);
  // The conversation's model and settings (#609): one owner for the header,
  // the command popups and the send path. Hydrated from the conversation row,
  // every change saved as it is made.
  const conversationSettings = useConversationSettings(id);
  // This conversation's thread: its rows and its turn (shared/turns), which
  // keeps running when the page shows another conversation.
  const thread = useConversationThread(id, conversationSettings);
  const { turnSnapshot, displayedMessages, ephemeral, folder, folderMissing, openWorkFolder } =
    thread;
  const liveHere = turnSnapshot.live !== null;
  // The answer paused on a permission card: nothing is sent until the user
  // answers it (the composer stays editable, Stop refuses the card).
  const approvalWaiting = turnSnapshot.pendingApproval !== null;
  const sendBlockedByApproval = t("chat:composer.sendBlockedByApproval");
  // A turn that died because the graphics card could not run the model carries
  // an engine code on its error event. The red bubble stays as it is; the code
  // additionally opens the decision dialog — held by the store, shown when the
  // page displays this conversation (it names the conversation's model).
  const engineFailure = turnSnapshot.engineFailure;
  // The models are read again each time a restarted backend is ready.
  const backendReadyCount = useBackendReadyCount();
  const { completionCount } = useDownloadModal();
  const { scrollRef, scrolledUp, follow, backToBottom } = useFollowBottom(id, displayedMessages);
  // The store is told what the page shows: a turn ending here ends seen (no
  // sidebar badge).
  useEffect(() => {
    setViewing(id);
    return () => setViewing(null);
  }, [id]);
  // Load the available models list. The header names the conversation's
  // model by looking its id up in this list, whichever of the two loads lands
  // first (#217). Read again when a restarted backend is ready, and when the
  // installed models change (a download, a step of a model update).
  useEffect(() => {
    withCloudModels(tracedFetch(`${API_BASE_URL}/llms/local`).then((res) => res.json()))
      .then((data) => {
        setModels(Array.isArray(data) ? data : []);
      })
      .catch((err) => {
        log.error("Failed to fetch models", err);
      })
      .finally(() => {
        setModelsLoaded(true);
      });
  }, [backendReadyCount, completionCount]);

  // Export this conversation as Markdown (#430, /export): the save dialog is
  // main's; a cancelled dialog is not a failure.
  const [exportError, setExportError] = useState("");
  const exportThisConversation = async () => {
    try {
      await exportConversation(id, { t });
    } catch (err) {
      log.error("Conversation export failed", failureForLog(err));
      setExportError(t("chat:export.failed", { error: requestErrorText(err) }));
    }
  };

  // What the slash commands do here, and the state their popups need.
  const commands = useConversationCommands(id, {
    settings: conversationSettings,
    thread,
    models,
    modelsLoaded,
    scrollRef,
    engineFailure,
    // The new-conversation page shows the notice and the current list.
    onGone: (notice) => navigate(HOME_PATH, { state: { notice } }),
    onExport: exportThisConversation,
  });
  const { model, modelOrphaned, compacting, runCommand } = commands;

  // A message sent, edited or answered again: the view follows the new
  // answer, and what the previous request left is gone.
  const onNewTurn = () => {
    follow();
    commands.startTurn();
  };
  const actions = useThreadGestures(id, thread, {
    modelReady: !modelOrphaned,
    locked: compacting,
    onNewTurn,
    onNotice: commands.setNotice,
  });

  // A sent message makes the /context snapshots stale, and drops any still
  // on its way. The turn itself belongs to the session store: it starts at
  // once when the engine is free, waits its turn otherwise, and keeps running
  // wherever the user goes.
  // Stop keeps the partial answer (the backend persists it). Messages still
  // queued here leave the queue and come back into this conversation's
  // composer, in order, above what is typed; nothing is sent by itself. The
  // backend says which come back: one that slipped into the answer stays in
  // the conversation (the store's `returnQueued`).
  // While a card waits, Stop refuses it (the backend saves the answer as
  // interrupted).
  const handleStop = () => {
    returnQueued(id);
    if (!liveHere && approvalWaiting) {
      stopApproval(id);
      return;
    }
    stopTurn(id);
  };
  useStopOnEscape(liveHere || Boolean(actions.pendingRewrite) || approvalWaiting, handleStop);

  const recallLastQueued = () => returnLastQueued(id);

  const sendMessage = (question, images = [], imagePaths = [], attachmentPaths = []) => {
    onNewTurn();
    sendTurn(id, {
      question,
      images,
      imagePaths,
      attachments: attachmentPaths,
      // The newest persisted row the page knows of: only rows the turn
      // itself creates may cover its bubbles (#303).
      baselineRowId: actions.newestRowId(),
    });
  };

  return (
    <div className="flex h-full overflow-hidden">
      <main className="flex-1 flex flex-col bg-gradient-to-br from-[#041915] to-[#0f2d27] overflow-hidden">
        <div className="relative flex justify-center w-full px-8 pt-6">
          <ConversationHeader
            key={id}
            modelName={model?.name ?? ""}
            provider={model?.provider ?? null}
            attention={modelOrphaned}
            models={models}
            currentModelId={conversationSettings.values.llm_id}
            onPickModel={commands.pickModel}
            modelLocked={commands.modelLocked}
            onOpenSettings={() => runCommand(CONFIG_COMMAND)}
            // Every command waits while /compact runs, the settings with them.
            settingsDisabled={compacting}
            ephemeral={ephemeral}
            folder={folder}
            folderMissing={folderMissing}
            onOpenFolder={openWorkFolder}
            saveFailed={conversationSettings.saveFailed}
          />
        </div>

        <ConversationThread
          thread={thread}
          actions={actions}
          scrollRef={scrollRef}
          onTakeBack={actions.handleTakeBack}
          onPullBack={actions.pullBackQueued}
        >
          <CommandRows commands={commands} />
        </ConversationThread>
        <div className="sticky bottom-0 left-0 right-0 px-10 py-10 backdrop-blur-md flex justify-center w-full">
          <div className="relative w-full max-w-lg">
            <JumpToBottomButton visible={scrolledUp} onClick={backToBottom} />
            {/* "KB present, embedding model missing" is a state, not a turn
                error (#594): the assistant's document search cannot embed
                until the model is back on disk, so say it here, with the
                download at hand. */}
            <KbEmbeddingBanner active={isKbAssistant(model)} />
            <ConversationNotices
              id={id}
              thread={thread}
              commands={commands}
              actions={actions}
              llmId={conversationSettings.values.llm_id}
            />
            {/* Where a message that did not start at once waits. One per
                conversation: coming back to one shows only a recent notice. */}
            <QueueNotice key={id} notice={turnSnapshot.queueNotice} />
            {folderMissing && (
              <div
                role="status"
                data-testid="folder-missing"
                className="mb-3 flex items-start gap-2 rounded-lg border border-amber-400/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-100"
              >
                <FolderX aria-hidden className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span className="min-w-0 break-words">
                  {t("chat:folder.missingNotice", { path: folder.path })}
                </span>
              </div>
            )}
            <QuestionInput
              draftKey={id}
              placeholder={
                model?.provider
                  ? t("chat:cloud.composer", { model: model.name, provider: model.provider.name })
                  : undefined
              }
              onSend={sendMessage}
              onStop={handleStop}
              onRecallQueued={recallLastQueued}
              answering={liveHere || approvalWaiting}
              sendBlockedReason={approvalWaiting && !liveHere ? sendBlockedByApproval : null}
              // Locked until the conversation's values are loaded: a turn
              // carries its instructions and sampling. Locked while /compact
              // runs too, its commands with it. NEVER locked by an answer
              // being written (#604): sending then waits its turn.
              disabled={compacting || modelOrphaned || !conversationSettings.loaded}
              // Without a usable model the "+" menu stays: /compact and
              // /context say to pick a model, /export still exports.
              plusMenuDisabled={compacting || !conversationSettings.loaded}
              // An ephemeral conversation is never exported: the "+" menu
              // leaves Export out; typed, /export says why.
              plusMenuHidden={ephemeral ? EPHEMERAL_PLUS_MENU_HIDDEN : NOTHING_HIDDEN}
              canAttachImages={canAttachImages(model)}
              maxImages={maxImagesForModel(model)}
              // While this conversation's turn is live, /model, /context and
              // /compact leave the drop-up; typed in full they run nothing
              // and the notice says to wait for the answer.
              commands={liveHere ? COMMANDS_WHILE_ANSWERING : COMMANDS}
              onCommand={runCommand}
              unavailableCommands={liveHere ? COMMANDS_GATED_WHILE_ANSWERING : []}
              onUnavailableCommand={commands.sayWaitForAnswer}
            />
          </div>
        </div>
      </main>

      {/* The popup of the command being run (/config, /effort, /model, and
          /compact's confirmation). */}
      <CommandPopups {...commands.popups} conversations={[{ id }]} />

      {/* The Markdown export failed (#430). */}
      <ErrorModal errorMessage={exportError} onClose={() => setExportError("")} />

      {/* The turn failed for a reason the app can act on. */}
      <EngineFailureModal notice={engineFailure} onDismiss={() => clearEngineFailure(id)} />
    </div>
  );
}
