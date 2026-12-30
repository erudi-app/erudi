import React, {
  useEffect,
  useLayoutEffect,
  useState,
  useCallback,
  useRef,
  useSyncExternalStore,
} from "react";
import { useParams, useNavigate } from "react-router-dom";
import { useTranslation } from "react-i18next";
import QuestionInput from "../components/QuestionInput";
import ConversationHeader from "../components/ConversationHeader";
import { exportConversation } from "../utils/conversationExport";
import ConversationThread from "../components/ConversationThread";
import MemoryWarning from "../components/MemoryWarning";
import useConversationThread from "../shared/turns/useConversationThread";
import useThreadGestures from "../shared/turns/useThreadGestures";
import useFollowBottom from "../shared/hooks/useFollowBottom";
import useStopOnEscape from "../shared/turns/useStopOnEscape";
import {
  clearEditNotice,
  clearEngineFailure,
  clearMemoryWarning,
  clearRegenerateNotice,
  engineVersion,
  returnLastQueued,
  returnQueued,
  send as sendTurn,
  setViewing,
  stop as stopTurn,
  stopApproval,
  subscribe as subscribeTurns,
} from "../shared/turns/turnStore";
import CommandPopups from "../components/CommandPopups";
import CommandNotice from "../components/CommandNotice";
import QueueNotice from "../components/QueueNotice";
import JumpToBottomButton from "../components/JumpToBottomButton";
import KbEmbeddingBanner from "../components/KbEmbeddingBanner";
import ContextUsagePanel from "../components/ContextUsagePanel";
import EngineFailureModal from "../components/modals/EngineFailureModal";
import ErrorModal from "../components/modals/ErrorModal";
import TypingIndicator from "../components/TypingIndicator";
import { API_BASE_URL } from "../config/api.js";
import apiClient, { tracedFetch } from "../services/api/client";
import { createLogger } from "../utils/logger";
import { HOME_PATH } from "../utils/routes";
import { canAttachImages, maxImagesForModel } from "../utils/modelCapabilities";
import { COMMAND_SCOPES, commandsFor } from "../utils/slashCommands";
import useConversationSettings from "../shared/hooks/useConversationSettings";
import { useBackendReadyCount } from "../shared/hooks/useBackendReadyCount";
import {
  compactingVersion,
  finishCompacting,
  isCompacting,
  startCompacting,
  subscribeCompacting,
} from "../shared/compactingConversations";
import { apiErrorCodeMessage, failureForLog, requestErrorText } from "../utils/apiErrors";

const log = createLogger("ConversationPage");

// The slash commands a conversation offers, in the composer and its "+" menu.
const COMMANDS = commandsFor(COMMAND_SCOPES.CONVERSATION);
// What the header's settings icon runs: the settings window.
const CONFIG_COMMAND = { name: "config", arg: null };
// What the "+" menu leaves out: export on an ephemeral conversation.
const EPHEMERAL_PLUS_MENU_HIDDEN = ["export"];
const NOTHING_HIDDEN = [];
// While THIS conversation's turn is live — from the send to the end of the
// stream — switching model waits for it to end (the header would name a model
// other than the one answering), and so do /context (a snapshot taken
// mid-turn would outlive the turn as if current) and /compact (the history it
// rewrites is being written). Applied to the model pickers (the header's and
// the settings window's) and in the composer.
const COMMANDS_DISABLED_WHILE_ANSWERING = ["model", "context", "compact"];
// What the composer's drop-up offers while this conversation answers.
const COMMANDS_WHILE_ANSWERING = COMMANDS.filter(
  (command) => !COMMANDS_DISABLED_WHILE_ANSWERING.includes(command.name)
);
const COMMANDS_GATED_WHILE_ANSWERING = COMMANDS.filter((command) =>
  COMMANDS_DISABLED_WHILE_ANSWERING.includes(command.name)
);
// A /compact the backend has not answered after this long is given up (the
// summary is bounded server-side; a model load that hangs is not).
const COMPACT_CEILING_MS = 10 * 60 * 1000;
// The re-read that follows it is waited for at most this long, so the
// conversation is always unlocked (a re-read that lands later still shows).
const COMPACT_REREAD_CEILING_MS = 60 * 1000;

/** `promise`, waited for at most `ms`: settles with it, or resolves after `ms`. */
function withinCeiling(promise, ms) {
  let timer;
  const ceiling = new Promise((resolve) => {
    timer = setTimeout(resolve, ms);
  });
  return Promise.race([promise, ceiling]).finally(() => clearTimeout(timer));
}
// What follows a /compact answer (#585): nothing more, the conversation's
// messages read again (its separator, or where it stands after a failure),
// the whole conversation loaded again (its model is gone: the header turns
// to "Please select a model"), or the page left (the conversation is gone).
const AFTER_COMPACT = Object.freeze({
  NONE: "none",
  REREAD: "reread",
  RELOAD: "reload",
  LEAVE: "leave",
});
// The refusals and failures with their own copy, by the backend's
// `detail.reason` or error type, and what follows each.
const COMPACT_ERRORS = {
  no_model: { key: "chat:commands.pickModelFirst", after: AFTER_COMPACT.RELOAD },
  unanswered_question: {
    key: "chat:compact.errors.unansweredQuestion",
    after: AFTER_COMPACT.REREAD,
  },
  ENGINE_BUSY: { key: "chat:compact.errors.busy", after: AFTER_COMPACT.REREAD },
  CONVERSATION_NOT_FOUND: { key: "chat:compact.errors.notFound", after: AFTER_COMPACT.LEAVE },
  COMPACTION_FAILED: { key: "chat:compact.errors.failed", after: AFTER_COMPACT.REREAD },
  COMPACTION_SEPARATOR_NOT_SAVED: {
    key: "chat:compact.errors.separatorNotSaved",
    after: AFTER_COMPACT.REREAD,
  },
};

/**
 * What a /compact answer (`ok`, its JSON `body` or null) says and what
 * follows it: `{ notice: { tone, key, values } | null, after }`. An error
 * without its own copy says the interface's sentence for its code when it
 * has one ("The summary failed: ...", `apiErrorCodeMessage`), else that the
 * summary did not come back; never the server's English message (#780).
 */
function compactOutcome(ok, body) {
  if (ok && body?.summarized === 0) {
    return {
      notice: { tone: "info", key: "chat:compact.nothingToCompact" },
      after: AFTER_COMPACT.NONE,
    };
  }
  if (ok && body?.summarized > 0) {
    return { notice: null, after: AFTER_COMPACT.REREAD };
  }
  const error = body?.error;
  const known = COMPACT_ERRORS[error?.detail?.reason] ?? COMPACT_ERRORS[error?.type];
  if (known) {
    return { notice: { tone: "error", key: known.key }, after: known.after };
  }
  const message = ok ? null : apiErrorCodeMessage(body);
  if (message) {
    return {
      notice: {
        tone: "error",
        key: "chat:compact.errors.failedWithMessage",
        values: { message },
      },
      after: AFTER_COMPACT.REREAD,
    };
  }
  return {
    notice: { tone: "error", key: "chat:compact.errors.unknown" },
    after: AFTER_COMPACT.REREAD,
  };
}
export default function ConversationPage() {
  const { t } = useTranslation();
  const { id } = useParams();
  const navigate = useNavigate();

  // +1 at each turn end, any conversation: the loaded model may have changed.
  const turnsEnded = useSyncExternalStore(subscribeTurns, engineVersion);

  // Unloads asked from the GPU contention notice: the settings window's Unload button
  // reads the loaded model again after each.
  const [cardsFreed, setCardsFreed] = useState(0);
  const cardFreed = useCallback(() => setCardsFreed((count) => count + 1), []);
  const [models, setModels] = useState([]);
  // The models list and the conversation load independently; the orphan
  // check below only fires once each has resolved, so the "missing model"
  // state never flashes during the initial load.
  const [modelsLoaded, setModelsLoaded] = useState(false);
  // The conversation's model and settings (#609): one owner for the header,
  // the command popups and the send path. Hydrated from the conversation row,
  // every change saved as it is made.
  const conversationSettings = useConversationSettings(id);
  const { changeModel } = conversationSettings;
  // This conversation's thread: its rows and its turn (shared/turns), which
  // keeps running when the page shows another conversation.
  const thread = useConversationThread(id, conversationSettings);
  const {
    turnSnapshot,
    displayedMessages,
    fetchMessages,
    readPendingApproval,
    loadFailed,
    conversationGone,
    ephemeral,
    reload,
    idRef,
    liveTurnId,
  } = thread;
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
  // The command being run (its popup is open), or null.
  const [openCommand, setOpenCommand] = useState(null);
  // The models are read again each time a restarted backend is ready.
  const backendReadyCount = useBackendReadyCount();
  const { scrollRef, scrolledUp, follow, backToBottom } = useFollowBottom(id, displayedMessages);
  // /compact (#585): whether one runs for this conversation (the session's
  // store, so leaving the page and coming back still shows it locked), the
  // runs this page started, and the one-line outcome of a command above the
  // composer.
  useSyncExternalStore(subscribeCompacting, compactingVersion);
  const compactingHere = isCompacting(id);
  const startedHereRef = useRef(new Set());
  const [commandNotice, setCommandNotice] = useState(null);
  // /context (#608): the usage snapshots drawn at the end of the thread. A
  // list of their own, never in `messages` (whose image carry-over goes by
  // index) and never stored: gone at the next send, re-read after /compact,
  // conversation switch or reload. The epoch moves at each of those, and a
  // usage read under an older epoch is dropped.
  const [contextPanels, setContextPanels] = useState([]);
  const contextPanelSeqRef = useRef(0);
  const contextEpochRef = useRef(0);
  const clearContextPanels = useCallback(() => {
    contextEpochRef.current += 1;
    setContextPanels([]);
  }, []);
  // The page-local notices start over while rendering, so no render shows the
  // previous conversation's state under the new id; the usage epoch moves in
  // the effect.
  const [seenConversationId, setSeenConversationId] = useState(id);
  if (seenConversationId !== id) {
    setSeenConversationId(id);
    setOpenCommand(null);
    setCommandNotice(null);
    setContextPanels([]);
  }
  useEffect(() => {
    contextEpochRef.current += 1;
  }, [id]);
  // The store is told what the page shows: a turn ending here ends seen (no
  // sidebar badge), and a memory warning is a statement about ONE
  // conversation on THIS machine right now — leaving the conversation clears
  // its warning, so coming back never shows a stale one (today's "never A's
  // warning over B" rule, kept).
  useEffect(() => {
    setViewing(id);
    return () => {
      setViewing(null);
      clearMemoryWarning(id);
    };
  }, [id]);
  // A memory warning is about the conversation's model too: when the user
  // picks another one, it no longer applies (and the GPU contention notice's
  // action would name a model that is not loaded). The first value read for
  // a conversation is not a change.
  const conversationLlmId = conversationSettings.values.llm_id;
  const seenLlmRef = useRef(null);
  useEffect(() => {
    const seen = seenLlmRef.current;
    seenLlmRef.current = { id, llmId: conversationLlmId };
    if (
      seen &&
      seen.id === id &&
      seen.llmId !== null &&
      seen.llmId !== undefined &&
      seen.llmId !== conversationLlmId
    ) {
      clearMemoryWarning(id);
    }
  }, [id, conversationLlmId]);
  // Load the available models list. The header names the conversation's
  // model by looking its id up in this list, whichever of the two loads lands
  // first (#217). Read again when a restarted backend is ready.
  useEffect(() => {
    tracedFetch(`${API_BASE_URL}/llms/local`)
      .then((res) => res.json())
      .then((data) => {
        setModels(Array.isArray(data) ? data : []);
      })
      .catch((err) => {
        log.error("Failed to fetch models", err);
      })
      .finally(() => {
        setModelsLoaded(true);
      });
  }, [backendReadyCount]);

  // The /context panels describe one request: they go when a turn starts
  // (sent here, or a queued one the store dispatched), and when one ends
  // (a snapshot taken while it streamed describes a request already sent).
  // Applied while rendering, like the conversation-switch resets above; the
  // epoch moves in the effect.
  const turnMark = `${liveTurnId ?? ""}:${turnSnapshot.endedSeq}`;
  const [seenTurnMark, setSeenTurnMark] = useState(turnMark);
  if (seenTurnMark !== turnMark) {
    setSeenTurnMark(turnMark);
    setContextPanels([]);
  }
  useEffect(() => {
    contextEpochRef.current += 1;
  }, [turnMark]);

  // The turn failed for a reason the app can act on: the dialog takes the
  // screen and the keyboard, so a command popup open meanwhile closes first.
  const [seenFailure, setSeenFailure] = useState(engineFailure);
  if (seenFailure !== engineFailure) {
    setSeenFailure(engineFailure);
    if (engineFailure) {
      setOpenCommand(null);
    }
  }

  // A /context panel or the /compact status row the user just asked for
  // shows at the end of the thread: bring it into view. Only when the thread
  // grows: closing a panel never moves the view.
  const scrolledForRef = useRef({ panels: 0, compacting: false });
  useEffect(() => {
    const previous = scrolledForRef.current;
    const grew = contextPanels.length > previous.panels || (compactingHere && !previous.compacting);
    scrolledForRef.current = { panels: contextPanels.length, compacting: compactingHere };
    if (grew && scrollRef.current) {
      scrollRef.current.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
    }
  }, [contextPanels.length, compactingHere, scrollRef]);

  // A /compact this page did not start (one started before the user left
  // the page and came back) re-reads the conversation when it ends, so its
  // separator shows.
  const rereadRef = useRef(fetchMessages);
  useLayoutEffect(() => {
    rereadRef.current = fetchMessages;
  });
  useEffect(() => {
    return subscribeCompacting((conversationId) => {
      if (
        conversationId === String(idRef.current) &&
        !isCompacting(conversationId) &&
        !startedHereRef.current.has(conversationId)
      ) {
        rereadRef.current?.();
      }
    });
  }, [idRef]);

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

  // Orphaned conversation (#225): its assigned model was deleted (llm_id null)
  // or no longer exists in the installed list. Sending is blocked and the
  // header turns red until the user switches to an installed model (the
  // header's picker, the settings window's Model section and /model stay
  // usable). An assigned model
  // whose weights are gone (an orphaned KB assistant, weights_available ===
  // false) can only fail, so it blocks the same way; undefined/null
  // weights_available (remote or older backend) never blocks.
  const llmId = conversationSettings.values.llm_id;
  const assignedModel = models.find((m) => m.id === llmId);
  const isModelOrphaned =
    conversationSettings.loaded &&
    modelsLoaded &&
    (llmId === null || !assignedModel || assignedModel.weights_available === false);

  const errorNotice = (key) => ({ tone: "error", text: t(key) });

  // /context (#608): GET the usage of the next request and draw it at the end
  // of the thread. Never loads the model. An answer for a conversation the
  // page has left, or read before a send or a re-read since, is dropped. A
  // conversation whose model is gone is loaded again (its header then asks
  // for a model) and told to pick one.
  const showContextUsage = async () => {
    const conversationId = id;
    const epoch = contextEpochRef.current;
    const current = () => idRef.current === conversationId && contextEpochRef.current === epoch;
    try {
      const usage = await apiClient.get(`/conversations/${conversationId}/context`);
      if (!current()) return;
      contextPanelSeqRef.current += 1;
      const key = contextPanelSeqRef.current;
      setContextPanels((prev) => [...prev, { key, usage }]);
    } catch (err) {
      // The API client wrote the request's record at the level of its status.
      if (!current()) return;
      if (err?.data?.error?.detail?.reason === "no_model") {
        reload();
        setCommandNotice(errorNotice("chat:commands.pickModelFirst"));
      } else {
        setCommandNotice(errorNotice("chat:context.failed"));
      }
    }
  };

  // /compact (#585), once confirmed. One run per conversation (a second
  // confirmation while it runs starts nothing), held in the session's store
  // so the conversation stays locked, its status row shown, wherever the
  // user goes meanwhile. POST through tracedFetch: no 30 s client timeout (a
  // summary can outlast it), a ceiling of 10 minutes instead. What follows
  // the answer (`compactOutcome`) happens only while the page still shows
  // this conversation, checked again after every wait.
  const compactConversation = async () => {
    const conversationId = id;
    if (!startCompacting(conversationId)) return;
    startedHereRef.current.add(conversationId);
    const here = () => idRef.current === conversationId;
    const controller = new AbortController();
    const ceiling = setTimeout(() => controller.abort(), COMPACT_CEILING_MS);
    let outcome;
    try {
      const res = await tracedFetch(`${API_BASE_URL}/conversations/${conversationId}/compact`, {
        method: "POST",
        signal: controller.signal,
      });
      let body = null;
      try {
        body = await res.json();
      } catch {
        // No JSON body: the outcome is unknown; compactOutcome says so.
      }
      outcome = compactOutcome(res.ok, body);
      if (outcome.notice?.tone === "error") {
        // The backend refused (4xx, its own INFO record) or failed (its WARNING
        // or ERROR record); this side records that the page told the user.
        const write = res.status >= 500 ? log.warn : log.info;
        write(`Manual compaction of conversation ${conversationId} ended in HTTP ${res.status}`, {
          type: body?.error?.type ?? null,
          reason: body?.error?.detail?.reason ?? null,
          // The server's English sentence, for the log only (#780).
          message: body?.error?.message ?? null,
        });
      }
    } catch {
      if (controller.signal.aborted) {
        log.warn(
          `Manual compaction of conversation ${conversationId} had no answer after ${COMPACT_CEILING_MS / 60000} min; gave up`
        );
      }
      // Otherwise tracedFetch wrote the request's api.failure record.
      outcome = {
        notice: { tone: "error", key: "chat:compact.errors.unknown" },
        after: AFTER_COMPACT.REREAD,
      };
    } finally {
      clearTimeout(ceiling);
    }
    try {
      if (!here()) return;
      const notice = outcome.notice
        ? { tone: outcome.notice.tone, text: t(outcome.notice.key, outcome.notice.values) }
        : null;
      if (outcome.after === AFTER_COMPACT.LEAVE) {
        // The conversation is gone: no re-read (it would only fail); the
        // new-conversation page shows the notice and the current list.
        navigate(HOME_PATH, { state: { notice } });
        return;
      }
      if (outcome.after === AFTER_COMPACT.RELOAD) {
        reload();
      } else if (outcome.after === AFTER_COMPACT.REREAD) {
        await withinCeiling(fetchMessages(), COMPACT_REREAD_CEILING_MS);
        if (!here()) return;
        clearContextPanels();
      }
      setCommandNotice(notice);
    } finally {
      // Ended first, then forgotten as this page's own run: the page's
      // listener must not take it for another page's run and re-read again.
      finishCompacting(conversationId);
      startedHereRef.current.delete(conversationId);
    }
  };

  // The header's picker and the Model popup pick through the same path: the
  // model's saved or recommended values come with it.
  // A card waiting here is refused by the backend when the model changes: the
  // conversation is read again once the switch is saved.
  const pickModel = async (model) => {
    const conversationId = id;
    const hadCard = Boolean(turnSnapshot.pendingApproval);
    const switched = await changeModel(model.id);
    if (hadCard && switched) {
      await readPendingApproval(conversationId);
      if (idRef.current === conversationId) fetchMessages();
    }
    return switched;
  };

  // A permission mode change refused the card waiting here: read the
  // conversation again (its answer then holds the refusal).
  const permissionsSettled = () => {
    const conversationId = id;
    readPendingApproval(conversationId).then(() => {
      if (idRef.current === conversationId) fetchMessages();
    });
  };

  // A command from the composer, its "+" menu or the header's settings icon
  // (/config). /context draws its panel and /export exports the conversation;
  // every other one opens its popup (/compact: its confirmation). A
  // conversation without a usable model is told to pick one for /compact and
  // /context, which would only fail; an ephemeral conversation is never
  // exported, and nothing is exported while /compact rewrites the history.
  // Why /model, /context or /compact did nothing while this conversation's
  // answer is being written.
  const sayWaitForAnswer = (command) =>
    setCommandNotice({
      tone: "info",
      text: t("chat:commands.waitForAnswer", { command: command.name }),
    });

  // The model waits for this conversation's answer and for a compaction.
  const modelLocked = compactingHere || liveHere;

  const runCommand = (command) => {
    setCommandNotice(null);
    // The header greys these and the composer never offers them while this
    // conversation's turn is live; a path around both (a popup chaining into
    // another command) still lands here, so the gate holds either way.
    if (liveHere && COMMANDS_DISABLED_WHILE_ANSWERING.includes(command.name)) {
      sayWaitForAnswer(command);
      return;
    }
    if ((command.name === "compact" || command.name === "context") && isModelOrphaned) {
      setCommandNotice(errorNotice("chat:commands.pickModelFirst"));
      return;
    }
    if (command.name === "context") {
      showContextUsage();
      return;
    }
    if (command.name === "export") {
      if (ephemeral) {
        setCommandNotice({ tone: "info", text: t("chat:commands.exportEphemeral") });
      } else if (compactingHere) {
        setCommandNotice({
          tone: "info",
          text: t("chat:commands.waitForCompaction", { command: command.name }),
        });
      } else {
        exportThisConversation();
      }
      return;
    }
    setOpenCommand(command);
  };

  // A message sent, edited or answered again: the view follows the new
  // answer, and what the previous request left is gone.
  const onNewTurn = () => {
    follow();
    clearContextPanels();
    setCommandNotice(null);
    clearRegenerateNotice(id);
    clearEditNotice(id);
  };
  const actions = useThreadGestures(id, thread, {
    modelReady: !isModelOrphaned,
    locked: compactingHere,
    onNewTurn,
    onNotice: setCommandNotice,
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
            modelName={assignedModel?.name ?? ""}
            attention={isModelOrphaned}
            models={models}
            currentModelId={conversationSettings.values.llm_id}
            onPickModel={pickModel}
            modelLocked={modelLocked}
            onOpenSettings={() => runCommand(CONFIG_COMMAND)}
            // Every command waits while /compact runs, the settings with them.
            settingsDisabled={compactingHere}
            ephemeral={ephemeral}
            saveFailed={conversationSettings.saveFailed}
          />
        </div>

        <ConversationThread
          thread={thread}
          actions={actions}
          scrollRef={scrollRef}
          onTakeBack={actions.handleTakeBack}
        >
          {contextPanels.map((panel) => (
            <ContextUsagePanel
              key={panel.key}
              usage={panel.usage}
              onDismiss={() => setContextPanels((prev) => prev.filter((p) => p.key !== panel.key))}
            />
          ))}
          {compactingHere && (
            <div
              role="status"
              className="flex items-center justify-center gap-2 text-xs italic text-gray-400"
            >
              <TypingIndicator size={6} />
              <span>{t("chat:message.compacting")}</span>
            </div>
          )}
        </ConversationThread>
        <div className="sticky bottom-0 left-0 right-0 px-10 py-10 backdrop-blur-md flex justify-center w-full">
          <div className="relative w-full max-w-lg">
            <JumpToBottomButton visible={scrolledUp} onClick={backToBottom} />
            {/* "KB present, embedding model missing" is a state, not a turn
                error (#594): the assistant's document search cannot embed
                until the model is back on disk, so say it here, with the
                download at hand. */}
            <KbEmbeddingBanner active={Boolean(assignedModel?.is_attached_to_kb)} />
            <MemoryWarning
              id={id}
              warning={turnSnapshot.memoryWarning}
              llmId={llmId}
              disabled={compactingHere}
              onFreed={cardFreed}
            />
            {conversationGone && (
              <div
                role="status"
                className="mb-3 px-3 py-2 rounded-lg bg-white/5 border border-white/10 text-gray-300 text-xs"
              >
                {t("chat:conversation.gone")}
              </div>
            )}
            {loadFailed && (
              <div
                role="alert"
                className="mb-3 flex items-center justify-between gap-3 px-3 py-2 rounded-lg bg-red-500/10 border border-red-500/30 text-red-200 text-xs"
              >
                <span>{t("chat:conversation.loadFailed")}</span>
                <button
                  type="button"
                  onClick={reload}
                  className="shrink-0 rounded-md px-2.5 py-1 font-semibold bg-white/10 hover:bg-white/15 border border-white/20 text-gray-100 transition"
                >
                  {t("common:actions.retry")}
                </button>
              </div>
            )}
            <CommandNotice notice={commandNotice} onDismiss={() => setCommandNotice(null)} />
            <CommandNotice
              notice={actions.regenerateNotice}
              onDismiss={() => clearRegenerateNotice(id)}
            />
            <CommandNotice notice={actions.editNotice} onDismiss={() => clearEditNotice(id)} />
            {/* Where a message that did not start at once waits. One per
                conversation: coming back to one shows only a recent notice. */}
            <QueueNotice key={id} notice={turnSnapshot.queueNotice} />
            <QuestionInput
              draftKey={id}
              onSend={sendMessage}
              onStop={handleStop}
              onRecallQueued={recallLastQueued}
              answering={liveHere || approvalWaiting}
              sendBlockedReason={approvalWaiting && !liveHere ? sendBlockedByApproval : null}
              // Locked until the conversation's values are loaded: a turn
              // carries its instructions and sampling. Locked while /compact
              // runs too, its commands with it. NEVER locked by an answer
              // being written (#604): sending then waits its turn.
              disabled={compactingHere || isModelOrphaned || !conversationSettings.loaded}
              // Without a usable model the "+" menu stays: /compact and
              // /context say to pick a model, /export still exports.
              plusMenuDisabled={compactingHere || !conversationSettings.loaded}
              // An ephemeral conversation is never exported: the "+" menu
              // leaves Export out; typed, /export says why.
              plusMenuHidden={ephemeral ? EPHEMERAL_PLUS_MENU_HIDDEN : NOTHING_HIDDEN}
              canAttachImages={canAttachImages(assignedModel)}
              maxImages={maxImagesForModel(assignedModel)}
              // While this conversation's turn is live, /model, /context and
              // /compact leave the drop-up; typed in full they run nothing
              // and the notice says to wait for the answer.
              commands={liveHere ? COMMANDS_WHILE_ANSWERING : COMMANDS}
              onCommand={runCommand}
              unavailableCommands={liveHere ? COMMANDS_GATED_WHILE_ANSWERING : []}
              onUnavailableCommand={sayWaitForAnswer}
            />
          </div>
        </div>
      </main>

      {/* The popup of the command being run (/config, /effort, /model, and
          /compact's confirmation). */}
      <CommandPopups
        command={openCommand}
        onClose={() => setOpenCommand(null)}
        onCommand={runCommand}
        // Saving defaults reads this conversation's values: they are being
        // consumed while its answer is written, so the save waits for it.
        saveDefaultsDisabled={compactingHere || liveHere}
        settings={conversationSettings}
        model={assignedModel}
        models={models}
        onPickModel={pickModel}
        modelLocked={modelLocked}
        modelAttention={isModelOrphaned}
        // The settings window's Unload button reads the loaded model again
        // when a turn has completed anywhere (turnsEnded), when this
        // conversation's turn starts (liveHere), when the model changes and
        // when the GPU contention notice unloaded it (cardsFreed).
        unloadRefreshKey={`${turnsEnded}:${liveHere}:${llmId}:${cardsFreed}`}
        onCompact={compactConversation}
        conversationId={id}
        onPermissionsSettled={permissionsSettled}
      />

      {/* The Markdown export failed (#430). */}
      <ErrorModal errorMessage={exportError} onClose={() => setExportError("")} />

      {/* The turn failed for a reason the app can act on. */}
      <EngineFailureModal notice={engineFailure} onDismiss={() => clearEngineFailure(id)} />
    </div>
  );
}
