import React, { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import { Trash } from "lucide-react";
import CommandNotice from "./CommandNotice";
import ConversationThread from "./ConversationThread";
import GradientBox from "./GradientBox";
import HeaderBar from "./HeaderBar";
import MemoryWarning from "./MemoryWarning";
import RetryNotice from "./RetryNotice";
import CustomizePromptModal from "./modals/CustomizePromptModal";
import EngineFailureModal from "./modals/EngineFailureModal";
import useConversationSettings from "../shared/hooks/useConversationSettings";
import useFollowBottom from "../shared/hooks/useFollowBottom";
import {
  rememberModel,
  rememberSetting,
  reopenPanel,
  replacementModel,
  returnArenaPrompt,
  takeBackArena,
} from "../shared/turns/arenaStore";
import {
  clearEditNotice,
  clearEngineFailure,
  clearMemoryWarning,
  clearRegenerateNotice,
} from "../shared/turns/turnStore";
import useConversationThread from "../shared/turns/useConversationThread";
import useThreadGestures from "../shared/turns/useThreadGestures";
import { hasMissingWeights } from "../utils/modelWeights";

const nothing = () => {};
// The user's bubble, the Arena's own green.
const USER_BUBBLE_CLASS = "bg-emerald-900/40";

/**
 * One panel of the Arena: a header (its model, its creativity and diversity,
 * its instructions, its removal) over the thread of its side, an ephemeral
 * conversation drawn as the conversation page draws one. `panel` is the Arena
 * store's; `running` locks the settings while the Arena answers.
 */
export default function ArenaPanel({
  panel,
  models,
  running,
  keptTurns,
  sentSeq,
  removable,
  onRemove,
  className = "",
}) {
  const { t } = useTranslation();
  const model = models.find((m) => m.id === panel.llmId);
  const removal = (
    <div className="flex items-center pt-3 flex-shrink-0">
      <button
        className={`p-1 ${
          removable
            ? "text-gray-400 hover:text-gray-200 cursor-pointer"
            : "text-gray-600 cursor-not-allowed opacity-50"
        }`}
        onClick={onRemove}
        disabled={!removable}
        title={removable || running ? t("arena:panel.delete") : t("arena:panel.deleteLast")}
      >
        <Trash className="w-5 h-5 mt-2" />
      </button>
    </div>
  );
  return (
    <GradientBox
      data-testid="arena-panel"
      data-model={model?.name ?? ""}
      data-conversation-id={panel.conversationId ?? ""}
      className={`flex flex-col mx-2 min-w-[320px] h-[80vh] transition-all duration-300 ease-in-out ${className}`}
    >
      {panel.conversationId ? (
        // Keyed by its conversation: a new comparison starts from nothing.
        <ArenaSide
          key={panel.conversationId}
          panel={panel}
          model={model}
          models={models}
          running={running}
          keptTurns={keptTurns}
          sentSeq={sentSeq}
          removal={removal}
        />
      ) : (
        <>
          <PanelHeader removal={removal} models={models} currentModel={model?.name} disabled />
          {panel.openFailed && <RetryNotice onRetry={() => reopenPanel(panel.id)} />}
        </>
      )}
    </GradientBox>
  );
}

function PanelHeader({ removal, onChange = nothing, onModelChange = nothing, ...header }) {
  return (
    <div className="flex items-start justify-between pb-2 gap-2">
      <div className="flex-1 min-w-0">
        <HeaderBar
          onLiveChange={onChange}
          onApply={onChange}
          onCustomizePrompt={nothing}
          onModelChange={onModelChange}
          {...header}
        />
      </div>
      {removal}
    </div>
  );
}

function ArenaSide({ panel, model, models, running, keptTurns, sentSeq, removal }) {
  const { t } = useTranslation();
  const id = panel.conversationId;
  const settings = useConversationSettings(id);
  const { values, loaded, setField, saveFailed } = settings;
  const thread = useConversationThread(id, settings);
  const { turnSnapshot, displayedMessages, loadFailed, reload, pickModel } = thread;
  // A prompt sent brings the view back to the bottom, as in a conversation.
  const { scrollRef, follow } = useFollowBottom(`${id}:${sentSeq}`, displayedMessages);
  const [editingPrompt, setEditingPrompt] = useState(false);
  const [notice, setNotice] = useState(null);

  // What the user sets here is what the panel's next comparison starts from.
  const set = (field, value) => {
    rememberSetting(panel.id, field, value);
    setField(field, value);
  };
  useEffect(() => {
    if (loaded) rememberModel(panel.id, values);
  }, [loaded, panel.id, values]);

  // Its model is no longer installed (or its weights are gone): the side goes
  // on with the model at its place, when there is one.
  const orphaned = loaded && !models.some((m) => m.id === values.llm_id && !hasMissingWeights(m));
  const replacementId = orphaned ? (replacementModel(panel.id)?.id ?? null) : null;
  useEffect(() => {
    if (replacementId !== null) pickModel(replacementId);
    // One switch per replacement: `pickModel` is a new function each render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [replacementId]);

  // The memory warning is about this computer now: leaving clears it.
  useEffect(() => () => clearMemoryWarning(id), [id]);

  const onNewTurn = () => {
    follow();
    setNotice(null);
    clearRegenerateNotice(id);
    clearEditNotice(id);
  };
  const actions = useThreadGestures(id, thread, {
    modelReady: loaded && !orphaned,
    onNewTurn,
    onNotice: setNotice,
  });

  const takeBack = async (turnId) => {
    const confirmed = await takeBackArena(turnId);
    if (!confirmed) setNotice({ tone: "error", text: t("chat:message.takeBackFailed") });
  };

  const savePrompt = (prompt) => set("custom_prompt", prompt);
  const changeSampling = ({ temperature, topP }) => {
    if (temperature !== values.temperature) set("temperature", temperature);
    if (topP !== values.top_p) set("top_p", topP);
  };

  return (
    <>
      <PanelHeader
        removal={removal}
        initialTemperature={values.temperature ?? undefined}
        initialTopP={values.top_p ?? undefined}
        onChange={changeSampling}
        onCustomizePrompt={() => setEditingPrompt(true)}
        disabled={running || !loaded}
        models={models}
        currentModel={model?.name}
        onModelChange={(name) => pickModel(models.find((m) => m.name === name).id)}
      />
      {saveFailed && (
        <p role="alert" className="pb-2 text-xs text-red-300/90">
          {t("chat:config.saveFailed")}
        </p>
      )}
      <ConversationThread
        thread={thread}
        actions={actions}
        scrollRef={scrollRef}
        onTakeBack={takeBack}
        onPullBack={returnArenaPrompt}
        keptTurns={keptTurns}
        userBubbleClass={USER_BUBBLE_CLASS}
        className="min-h-0 pt-4 pb-6"
      />
      {loadFailed && <RetryNotice onRetry={reload} />}
      <MemoryWarning id={id} warning={turnSnapshot.memoryWarning} llmId={values.llm_id} />
      <CommandNotice notice={notice} onDismiss={() => setNotice(null)} />
      <CommandNotice
        notice={actions.regenerateNotice}
        onDismiss={() => clearRegenerateNotice(id)}
      />
      <CommandNotice notice={actions.editNotice} onDismiss={() => clearEditNotice(id)} />
      {/* Over the whole window, not inside the panel. */}
      {createPortal(
        <>
          <CustomizePromptModal
            isOpen={editingPrompt}
            onClose={() => setEditingPrompt(false)}
            customPrompt={values.custom_prompt ?? ""}
            onSave={savePrompt}
          />
          <EngineFailureModal
            notice={turnSnapshot.engineFailure}
            onDismiss={() => clearEngineFailure(id)}
          />
        </>,
        document.body
      )}
    </>
  );
}

const PANEL_SHAPE = PropTypes.shape({
  id: PropTypes.number.isRequired,
  llmId: PropTypes.number,
  conversationId: PropTypes.string,
  openFailed: PropTypes.bool.isRequired,
});

ArenaPanel.propTypes = {
  panel: PANEL_SHAPE.isRequired,
  models: PropTypes.array.isRequired,
  running: PropTypes.bool.isRequired,
  // The turns another panel is already answering the prompt of (a string of
  // turn ids): they wait here, and no click takes them back.
  keptTurns: PropTypes.string.isRequired,
  // The number of the last prompt sent, or null.
  sentSeq: PropTypes.number,
  removable: PropTypes.bool.isRequired,
  onRemove: PropTypes.func.isRequired,
  className: PropTypes.string,
};

ArenaSide.propTypes = {
  panel: PANEL_SHAPE.isRequired,
  model: PropTypes.object,
  models: PropTypes.array.isRequired,
  running: PropTypes.bool.isRequired,
  keptTurns: PropTypes.string.isRequired,
  sentSeq: PropTypes.number,
  removal: PropTypes.node.isRequired,
};

PanelHeader.propTypes = {
  removal: PropTypes.node.isRequired,
  onChange: PropTypes.func,
  onModelChange: PropTypes.func,
};
