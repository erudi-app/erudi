import React, { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import { createPortal } from "react-dom";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import { Trash } from "lucide-react";
import CommandPopups from "./CommandPopups";
import CommandRows from "./CommandRows";
import ConversationHeader from "./ConversationHeader";
import ConversationNotices from "./ConversationNotices";
import ConversationThread from "./ConversationThread";
import GradientBox from "./GradientBox";
import JumpToBottomButton from "./JumpToBottomButton";
import RetryNotice from "./RetryNotice";
import useConversationSettings from "../shared/hooks/useConversationSettings";
import useFollowBottom from "../shared/hooks/useFollowBottom";
import { installedModel } from "../shared/modelSuccessors";
import {
  forgetReplaced,
  forgetSamplingFor,
  rememberModel,
  rememberSetting,
  reopenPanel,
  replacementModel,
  returnArenaPrompt,
  takeBackArena,
} from "../shared/turns/arenaStore";
import useConversationCommands from "../shared/turns/useConversationCommands";
import useConversationThread from "../shared/turns/useConversationThread";
import useThreadGestures from "../shared/turns/useThreadGestures";

const nothing = () => {};
// The user's bubble, the Arena's own green.
const USER_BUBBLE_CLASS = "bg-emerald-900/40";
// What the header's settings icon runs: the settings window.
const CONFIG_COMMAND = { name: "config", arg: null };

/**
 * One panel of the Arena: the header of a conversation (its model, its
 * settings window) and the panel's removal, over the thread of its side, an
 * ephemeral conversation drawn and driven as the conversation page does.
 * `panel` is the Arena store's, `position` its place from 1. `onSide(panelId,
 * side)` hands the page what its composer needs of the side (`ArenaSide`), null
 * once it is gone.
 */
export default function ArenaPanel({
  panel,
  position,
  models,
  modelsLoaded,
  running,
  keptTurns,
  engineFailure,
  removable,
  onRemove,
  onSide,
  className = "",
}) {
  const { t } = useTranslation();
  const model = installedModel(models, panel.llmId);
  const removalLabel = removable || running ? t("arena:panel.delete") : t("arena:panel.deleteLast");
  const removal = (
    <div className="flex-shrink-0">
      <button
        type="button"
        className={`p-1 ${
          removable
            ? "text-gray-400 hover:text-gray-200 cursor-pointer"
            : "text-gray-600 cursor-not-allowed opacity-50"
        }`}
        onClick={onRemove}
        disabled={!removable}
        title={removalLabel}
        aria-label={removalLabel}
      >
        <Trash aria-hidden className="w-5 h-5" />
      </button>
    </div>
  );
  return (
    <GradientBox
      data-testid="arena-panel"
      data-model={model?.name ?? ""}
      data-conversation-id={panel.conversationId ?? ""}
      role="region"
      aria-label={t("arena:panel.label", { position, model: model?.name ?? "" })}
      className={`flex flex-col min-w-0 h-[80vh] transition-all duration-300 ease-in-out ${className}`}
    >
      {panel.conversationId ? (
        // Keyed by its conversation: a new comparison starts from nothing.
        <ArenaSide
          key={panel.conversationId}
          panel={panel}
          models={models}
          modelsLoaded={modelsLoaded}
          keptTurns={keptTurns}
          engineFailure={engineFailure}
          removal={removal}
          onSide={onSide}
        />
      ) : (
        <>
          <PanelHeader
            removal={removal}
            models={models}
            modelName={model?.name}
            provider={model?.provider ?? null}
            onPickModel={nothing}
            modelLocked
            onOpenSettings={nothing}
            settingsDisabled
          />
          {panel.openFailed && <RetryNotice onRetry={() => reopenPanel(panel.id)} />}
        </>
      )}
    </GradientBox>
  );
}

function PanelHeader({ removal, ...header }) {
  return (
    <div className="relative z-20 flex items-center justify-between pb-2 gap-2">
      <div className="flex-1 min-w-0">
        <ConversationHeader {...header} />
      </div>
      {removal}
    </div>
  );
}

function ArenaSide({ panel, models, modelsLoaded, keptTurns, engineFailure, removal, onSide }) {
  const { t } = useTranslation();
  const id = panel.conversationId;
  const own = useConversationSettings(id);
  const { values, loaded, saveFailed } = own;
  // What the user sets here is what the panel's next comparison starts from.
  const settings = useMemo(
    () => ({
      ...own,
      setField: (field, value) => {
        rememberSetting(panel.id, field, value);
        own.setField(field, value);
      },
      changeModel: (llmId) => forgetSamplingFor(panel.id, own.changeModel(llmId)),
    }),
    [own, panel.id]
  );
  const thread = useConversationThread(id, settings);
  const { displayedMessages, loadFailed, conversationGone, reload, pickModel } = thread;
  const { scrollRef, scrolledUp, follow, backToBottom } = useFollowBottom(id, displayedMessages);
  const commands = useConversationCommands(id, {
    settings,
    thread,
    models,
    modelsLoaded,
    scrollRef,
    engineFailure,
    // Read again, it says that it no longer exists.
    onGone: reload,
  });
  const { model, modelOrphaned, compacting } = commands;

  useEffect(() => {
    if (loaded) rememberModel(panel.id, values);
  }, [loaded, panel.id, values]);
  useEffect(() => {
    if (saveFailed) forgetReplaced(panel.id, own.getValues());
  }, [saveFailed, panel.id, own]);

  // Its model is no longer installed (or its weights are gone): the side goes
  // on with the model at its place, when there is one.
  const replacementId = modelOrphaned ? (replacementModel(panel.id)?.id ?? null) : null;
  useEffect(() => {
    if (replacementId !== null) pickModel(replacementId);
    // One switch per replacement: `pickModel` is a new function each render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [replacementId]);

  // A message sent, edited or answered again: the view follows the new
  // answer, and what the previous request left is gone.
  const onNewTurn = () => {
    follow();
    commands.startTurn();
  };
  const actions = useThreadGestures(id, thread, {
    modelReady: loaded && !modelOrphaned,
    locked: compacting,
    onNewTurn,
    onNotice: commands.setNotice,
  });

  // The page's composer runs its commands on every side.
  const doRef = useRef(null);
  useLayoutEffect(() => {
    doRef.current = { ...commands, onNewTurn };
  });
  const side = useMemo(
    () => ({
      conversationId: id,
      settings,
      model,
      gone: conversationGone,
      // Whether it can be asked something: read, on a model that can answer.
      ready: loaded && !loadFailed && !conversationGone && !modelOrphaned && !compacting,
      startTurn: () => doRef.current.onNewTurn(),
      runCommand: (command) => doRef.current.runCommand(command),
      compact: () => doRef.current.compact(),
      pickModel: (picked) => doRef.current.pickModel(picked),
      permissionsSettled: () => doRef.current.popups.onPermissionsSettled(),
    }),
    [id, settings, model, loaded, loadFailed, conversationGone, modelOrphaned, compacting]
  );
  useEffect(() => {
    onSide(panel.id, side);
  }, [onSide, panel.id, side]);
  useEffect(() => () => onSide(panel.id, null), [onSide, panel.id]);

  const rememberMode = (_, mode) => rememberSetting(panel.id, "permission_mode", mode);
  const takeBack = async (turnId) => {
    const confirmed = await takeBackArena(turnId);
    if (!confirmed) {
      commands.setNotice({ tone: "error", text: t("chat:message.takeBackFailed") });
    }
  };

  return (
    <>
      <PanelHeader
        removal={removal}
        modelName={model?.name}
        provider={model?.provider ?? null}
        attention={modelOrphaned && replacementId === null}
        models={models}
        currentModelId={values.llm_id}
        onPickModel={commands.pickModel}
        modelLocked={commands.modelLocked || !loaded}
        onOpenSettings={() => commands.runCommand(CONFIG_COMMAND)}
        settingsDisabled={compacting || !loaded}
        saveFailed={saveFailed}
      />
      <ConversationThread
        thread={thread}
        actions={actions}
        scrollRef={scrollRef}
        onTakeBack={takeBack}
        onPullBack={returnArenaPrompt}
        keptTurns={keptTurns}
        userBubbleClass={USER_BUBBLE_CLASS}
        className="min-h-0 pt-4 pb-6"
      >
        <CommandRows commands={commands} />
      </ConversationThread>
      <div className="relative">
        <JumpToBottomButton visible={scrolledUp} onClick={backToBottom} />
        <ConversationNotices
          id={id}
          thread={thread}
          commands={commands}
          actions={actions}
          llmId={values.llm_id}
        />
      </div>
      {/* Over the whole window, not inside the panel. */}
      {createPortal(
        <CommandPopups {...commands.popups} conversations={[{ id }]} onModePicked={rememberMode} />,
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
  position: PropTypes.number.isRequired,
  models: PropTypes.array.isRequired,
  // Whether the page has read the installed models since it opened.
  modelsLoaded: PropTypes.bool.isRequired,
  running: PropTypes.bool.isRequired,
  // The turns no click takes back into the composer (a string of turn ids).
  keptTurns: PropTypes.string.isRequired,
  engineFailure: PropTypes.object,
  removable: PropTypes.bool.isRequired,
  onRemove: PropTypes.func.isRequired,
  onSide: PropTypes.func.isRequired,
  className: PropTypes.string,
};

ArenaSide.propTypes = {
  panel: PANEL_SHAPE.isRequired,
  models: PropTypes.array.isRequired,
  modelsLoaded: PropTypes.bool.isRequired,
  keptTurns: PropTypes.string.isRequired,
  engineFailure: PropTypes.object,
  removal: PropTypes.node.isRequired,
  onSide: PropTypes.func.isRequired,
};

PanelHeader.propTypes = {
  removal: PropTypes.node.isRequired,
};
