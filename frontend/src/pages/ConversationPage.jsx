import React, {
  useEffect,
  useLayoutEffect,
  useMemo,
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
import { markEphemeral } from "../utils/ephemeralConversations";
import useConversationFolder from "../shared/hooks/useConversationFolder";
import useConversationTurn from "../shared/turns/useConversationTurn";
import useStopOnEscape from "../shared/turns/useStopOnEscape";
import { composerContentOf, queueRestore } from "../shared/composerDrafts";
import {
  acknowledgeSettled,
  answerApproval,
  approvalReadMark,
  cancelQueuedRewrite,
  clearEditNotice,
  clearEngineFailure,
  clearMemoryWarning,
  clearRegenerateNotice,
  coverRegenerate,
  edit as editTurn,
  engineVersion,
  getSnapshot,
  regenerate as regenerateTurn,
  reconcileQueue,
  registerFlusher,
  retract as retractTurn,
  returnLastQueued,
  returnQueued,
  returnQueuedItem,
  send as sendTurn,
  setPendingApproval,
  setViewing,
  stop as stopTurn,
  stopApproval,
  subscribe as subscribeTurns,
  takeBackLast as takeBackLastTurn,
} from "../shared/turns/turnStore";
import { isEngineBusy, subscribeEngineSlot } from "../shared/turns/engineSlot";
import FreeGraphicsCardButton from "../components/FreeGraphicsCardButton";
import CommandPopups from "../components/CommandPopups";
import CommandNotice from "../components/CommandNotice";
import QueueNotice from "../components/QueueNotice";
import QueuedMessage from "../components/QueuedMessage";
import JumpToBottomButton from "../components/JumpToBottomButton";
import KbEmbeddingBanner from "../components/KbEmbeddingBanner";
import ContextUsagePanel from "../components/ContextUsagePanel";
import EngineFailureModal from "../components/modals/EngineFailureModal";
import ErrorModal from "../components/modals/ErrorModal";
import DropFollowingDialog from "../components/modals/DropFollowingDialog";
import InlineMessageEditor from "../components/InlineMessageEditor";
import {
  TriangleExclamationPoint,
  Copy,
  Check,
  FileText,
  LoaderCircle,
  Pencil,
  RotateCcw,
  Star,
  Trash2,
  FolderX,
} from "lucide-react";
import TypingIndicator from "../components/TypingIndicator";
import MarkdownRenderer from "../components/MarkdownRenderer";
import TraceStrip from "../components/TraceStrip";
import PermissionEvents from "../components/permissions/PermissionEvents";
import CompactionMarker from "../components/CompactionMarker";
import ErrorDetails from "../components/ErrorDetails";
import { API_BASE_URL } from "../config/api.js";
import apiClient, { tracedFetch } from "../services/api/client";
import { createLogger } from "../utils/logger";
import { useConversationList } from "../shared/conversationList";
import { HOME_PATH } from "../utils/routes";
import { canAttachImages, maxImagesForModel } from "../utils/modelCapabilities";
import { COMMAND_SCOPES, commandsFor } from "../utils/slashCommands";
import useConversationSettings from "../shared/hooks/useConversationSettings";
import { useBackendReadyCount } from "../shared/hooks/useBackendReadyCount";
import { useDownloadModal } from "../contexts/DownloadModalContext";
import {
  compactingVersion,
  finishCompacting,
  isCompacting,
  startCompacting,
  subscribeCompacting,
} from "../shared/compactingConversations";
import {
  ERROR_SENTINEL,
  getAttachmentNames,
  getDisplayContent,
  getImagePaths,
  isGenericFailure,
} from "../utils/messageContent";
import { formatBytes } from "../utils/formatBytes";
import { withoutPastedImageFiles } from "../utils/pastedImagePaths";
import { withCuratedTurn } from "../utils/curatedTurns";
import { answerNoticeText, withNotices } from "../utils/answerNotices";
import { splitInterruptedAnswer } from "../utils/interruptedAnswer";
import {
  apiErrorCodeMessage,
  failureForLog,
  requestErrorText,
  responseError,
} from "../utils/apiErrors";
import {
  answerNoticesOf,
  automaticCompactions,
  curatedErrorOf,
  errorDetailOf,
  hasApprovalDecision,
  hasStripEvents,
  manualCompactions,
  permissionItemsOf,
} from "../utils/traceEvents";
import { isWaitingForApproval, withoutApprovalMarker } from "../utils/permissions";
import {
  anotherMessageFollows,
  keptFromSeparator,
  messageGestures,
} from "../utils/messageGestures";
import { readMessageRecord } from "../utils/messageRecord";

const log = createLogger("ConversationPage");

// Presentation-only tokens kept out of the JSX tree (they are class names and
// CSS, not copy).
const HIDE_SCROLLBAR_CSS = "::-webkit-scrollbar { display: none; }";

// The amber memory warning's copy, by the `reason` the backend sends.
const MEMORY_WARNING_KEYS = {
  bound: "chat:memoryWarning.bound",
  pressure: "chat:memoryWarning.pressure",
  pressure_external: "chat:memoryWarning.pressureExternal",
  gpu_contention: "chat:memoryWarning.gpuContention",
};
// Why an image of the thread is not shown, by the `reason` the main process's
// image reader refused it for (utils/imageReader.js).
const IMAGE_REFUSAL_KEYS = {
  too_large: "chat:message.imageRefused.tooLarge",
  not_image: "chat:message.imageRefused.notImage",
};
// The reload state's copy, by the `reason` of the `memory_reload` event.
const RELOAD_COPY = {
  memory: "chat:message.memoryReload",
  idle: "chat:message.idleReload",
  manual: "chat:message.manualReload",
};
// While the `gpu_contention` notice shows, the cached contention state is
// polled at this pace (the backend samples it every 10 s too).
const GPU_CONTENTION_STATUS_PATH = "/hardware/gpu_contention/status";
const GPU_CONTENTION_POLL_MS = 10_000;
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
const alignmentClassFor = (isUser) => (isUser ? "items-end" : "items-start");
const bubbleClassFor = (isUser, isError) => {
  if (isUser) {
    return "bg-[#191919] ml-auto rounded-tr-none text-white";
  }
  return isError ? "text-red-400 mr-auto rounded-tl-none" : " text-white mr-auto rounded-tl-none";
};

// Whether a fetched DB row matches a bubble the turn store still holds
// (#303): by persisted id when the backend sent one (the `turn` and `done`
// events), by content otherwise — the raw text, or the readable text with the
// internal attachment markers stripped (a stored user row carries them, the
// optimistic bubble does not).
const rowMatches = (row, sender, content, messageId) => {
  if (messageId !== null && messageId !== undefined) {
    return row.id === messageId;
  }
  if (row.sender !== sender) {
    return false;
  }
  const stored = (row.content || "").trim();
  const local = (content || "").trim();
  return stored === local || getDisplayContent(stored).trim() === local;
};

// Only a row persisted AFTER the turn was sent may cover its bubbles: each
// turn carries the highest row id its sender saw (`baselineRowId`), so an old
// row with the same text (a re-sent "continue", a second image-only message)
// never hides the new bubble and never releases a settled turn. Without a
// baseline (none was known at send time) any row may cover, as before.
const isNewRow = (row, baselineRowId) =>
  baselineRowId === null ||
  baselineRowId === undefined ||
  (typeof row.id === "number" && row.id > baselineRowId);

// A row covers at most ONE tail bubble: claimed rows are spent. Returns the
// covering row, or null.
const claimCoveringRow = (rows, used, baselineRowId, sender, content, messageId) => {
  for (const row of rows) {
    if (used.has(row.id) || !isNewRow(row, baselineRowId)) {
      continue;
    }
    if (rowMatches(row, sender, content, messageId)) {
      used.add(row.id);
      return row;
    }
  }
  return null;
};

// A settled assistant with nothing to show: a turn aborted before the model
// wrote a word. Its bubble is never rendered — the persisted row (the
// interrupted marker, B1) says what happened.
const settledAssistantEmpty = (settled) =>
  !settled.assistant.content && !settled.assistant.trace?.length;

// Waits between re-reads of the rows while a settled turn's assistant row is
// not written yet (0.3, 1, 3, 7, 15 s after the stop, then every 10 s), until
// about two minutes. The backend writes the interrupted answer within a few
// hundred milliseconds of the stop, so the first read lands close behind it.
const SETTLED_POLL_DELAYS_MS = [300, 700, 2000, 4000, 8000, 10000];
const SETTLED_POLL_GIVE_UP_MS = 120000;

// What covers a settled turn's ASSISTANT. A completed turn (`done`) matches
// by id, then by content. A turn that ended without `done` (stopped, lost
// connection) never matches by content — the backend persisted something
// else: the tokens in flight, or the notes and the interrupted marker — so
// the DB is authoritative: the first assistant row after the turn's own user
// row covers it.
const claimSettledAssistantRow = (rows, used, settled, userRow) => {
  if (settled.completed) {
    return claimCoveringRow(
      rows,
      used,
      settled.baselineRowId,
      "llm",
      settled.assistant.content,
      settled.assistantMessageId
    );
  }
  const floor = typeof userRow?.id === "number" ? userRow.id : settled.baselineRowId;
  for (const row of rows) {
    if (used.has(row.id) || row.sender !== "llm" || !isNewRow(row, floor)) {
      continue;
    }
    used.add(row.id);
    return row;
  }
  return null;
};

// A card's answer continues the answer that paused on the card (the same
// row): a refetch covers it once that row holds the card's decision.
const resumeCoveredBy = (rows, resume) =>
  rows.some(
    (row) =>
      row.id === resume.assistantMessageId && hasApprovalDecision(row.trace, resume.approvalId)
  );

// The bubble of a card's answer, in place of the paused row: that row's trace
// up to the card, then what the answer streamed.
const resumedBubble = (turn, streaming) => ({
  id: `turn-${turn.turnId}-assistant`,
  sender: "llm",
  content: turn.assistant.content,
  trace: [...turn.resume.priorTrace, ...(turn.assistant.trace ?? [])],
  streaming,
  reloading: streaming ? turn.assistant.reloading : undefined,
  compacting: streaming ? turn.assistant.compacting : undefined,
  local: true,
});

// The paused row a card's answer stands in for, hidden while the store shows
// it (live, or settled and not covered by a refetch yet), or null.
const resumedRowIdOf = (snapshot, rows) => {
  if (snapshot.live?.resume) {
    return snapshot.live.resume.assistantMessageId;
  }
  const resume = snapshot.settled?.resume;
  return resume && !resumeCoveredBy(rows, resume) ? resume.assistantMessageId : null;
};

// Whether a refetch covers the settled turn (what releases it): its user row
// first, then its assistant row by the rule above.
const settledCoveredBy = (rows, settled) => {
  if (settled.resume) {
    return resumeCoveredBy(rows, settled.resume);
  }
  const used = new Set();
  const userRow = claimCoveringRow(
    rows,
    used,
    settled.baselineRowId,
    "user",
    settled.user.content,
    settled.userMessageId
  );
  return Boolean(userRow && claimSettledAssistantRow(rows, used, settled, userRow));
};

// The thread the page renders is the fetched DB rows PLUS the turn store's
// tail: the settled turn a refetch does not cover yet (its DB insert raced,
// #303), the live turn's bubbles, then the queued messages. A blind list
// replacement here once erased streamed answers; now the store owns them and
// the fetched rows only ever cover them away.
const turnTail = (snapshot, fetched) => {
  const tail = [];
  const used = new Set();
  const userBubble = (turnId, user) => ({
    id: `turn-${turnId}-user`,
    sender: "user",
    content: user.content,
    images: user.images,
    attachmentNames: user.attachmentNames,
    // The turn's name: a compaction of this turn names it as the first
    // message it kept (`keptFromSeparator`).
    clientTurnId: turnId,
    local: true,
  });
  // The queued messages that slipped into a turn's answer (`user_injected`):
  // between its question and its answer, each until a fetched row covers it
  // (by its row id), its notices in its trace as the stored row carries them.
  const pushInjected = (turn) => {
    for (const injected of turn.injected ?? []) {
      if (
        claimCoveringRow(
          fetched,
          used,
          turn.baselineRowId,
          "user",
          injected.user.content,
          injected.userMessageId
        )
      ) {
        continue;
      }
      tail.push({
        ...userBubble(turn.turnId, injected.user),
        id: `turn-${turn.turnId}-injected-${injected.userMessageId}`,
        clientTurnId: injected.queueId,
        trace: injected.notices.map((notice) => ({ t: "notice", ...notice })),
      });
    }
  };
  const { settled, live, queue, retracting } = snapshot;
  if (settled?.resume) {
    if (!resumeCoveredBy(fetched, settled.resume) && !settledAssistantEmpty(settled)) {
      tail.push(resumedBubble(settled, false));
    }
  } else if (settled) {
    const userRow = claimCoveringRow(
      fetched,
      used,
      settled.baselineRowId,
      "user",
      settled.user.content,
      settled.userMessageId
    );
    if (!userRow) {
      tail.push(userBubble(settled.turnId, settled.user));
    }
    pushInjected(settled);
    const assistantRow = claimSettledAssistantRow(fetched, used, settled, userRow);
    if (!assistantRow && !settledAssistantEmpty(settled)) {
      tail.push({
        id: `turn-${settled.turnId}-assistant`,
        sender: "llm",
        content: settled.assistant.content,
        trace: settled.assistant.trace,
        streaming: false,
        local: true,
      });
    }
  }
  if (live?.resume) {
    tail.push(resumedBubble(live, true));
  } else if (live) {
    if (
      !claimCoveringRow(
        fetched,
        used,
        live.baselineRowId,
        "user",
        live.user.content,
        live.userMessageId
      )
    ) {
      tail.push(userBubble(live.turnId, live.user));
    }
    pushInjected(live);
    tail.push({
      id: `turn-${live.turnId}-assistant`,
      sender: "llm",
      content: live.assistant.content,
      trace: live.assistant.trace,
      streaming: true,
      reloading: live.assistant.reloading,
      compacting: live.assistant.compacting,
      local: true,
    });
  }
  // Below the live answer, so they move down as it grows; each keeps its id
  // when it becomes the live turn, and settles in place.
  for (const queued of queue) {
    // An edit or a regenerate waiting its turn shows nothing yet: the old
    // exchange stays as it is until the engine is free (its own pending line
    // says it waits).
    if (queued.regenerate || queued.edit) {
      continue;
    }
    tail.push({
      ...userBubble(queued.turnId, queued.user),
      queuedTurnId: queued.turnId,
      queueId: queued.queueId,
    });
  }
  // The message being taken back stays, dimmed, until the backend answers.
  if (retracting) {
    tail.push({ ...userBubble(retracting.turnId, retracting.user), retracting: true });
  }
  return tail;
};

// The rows a regenerate replaces are out of the thread while it runs and
// until a refetch covers it (the store's `hidden` range).
const withoutReplacedRows = (rows, hidden) =>
  hidden
    ? rows.filter(
        (row) =>
          !(typeof row.id === "number" && row.id >= hidden.fromRowId && row.id <= hidden.toRowId)
      )
    : rows;

// The paused row a card's answer stands in for leaves the thread meanwhile.
const withoutResumedRow = (rows, rowId) =>
  rowId === null || rowId === undefined ? rows : rows.filter((row) => row.id !== rowId);

// An answer with nothing to show but its permission events: paused on a card
// with no notice before its stored line (never shown), or settled before a
// refetch with no text.
const answerIsOnlyPermissions = (msg) =>
  (isWaitingForApproval(msg.content) && !withoutApprovalMarker(msg.content).trim()) ||
  (!msg.content && !msg.streaming && permissionItemsOf(msg.trace).length > 0);

export default function ConversationPage() {
  const { t } = useTranslation();
  const { id } = useParams();
  const navigate = useNavigate();

  // This conversation's turn, owned by the session store (shared/turns): it
  // keeps running when the page shows another conversation, and the page
  // reattaches to it by subscribing. `messages` below holds the fetched DB
  // rows only; the snapshot's tail is appended at render.
  const turnSnapshot = useConversationTurn(id);
  const liveHere = turnSnapshot.live !== null;
  // The answer paused on a permission card: nothing is sent until the user
  // answers it (the composer stays editable, Stop refuses the card).
  const approvalWaiting = turnSnapshot.pendingApproval !== null;
  const sendBlockedByApproval = t("chat:composer.sendBlockedByApproval");
  // Whether ANY turn holds the engine (this conversation, another one, the
  // Arena): what gates "Free the graphics card" and pauses the contention poll.
  const engineBusy = useSyncExternalStore(subscribeEngineSlot, isEngineBusy);
  // +1 at each turn end, any conversation: the loaded model may have changed.
  const turnsEnded = useSyncExternalStore(subscribeTurns, engineVersion);

  const [messages, setMessages] = useState([]);
  const [copiedMessageId, setCopiedMessageId] = useState(null);
  const [starredIds, setStarredIds] = useState({});
  const scrollRef = useRef(null);
  // Which conversation the current `messages` state belongs to. Session-only
  // image bytes are preserved from `prev` on a refetch, but ONLY when prev is
  // the same conversation — otherwise a previously-viewed chat's images bleed
  // onto a different chat by matching index/content.
  const loadedConvIdRef = useRef(null);

  // A turn that died because the graphics card could not run the model carries
  // an engine code on its error event. The red bubble stays as it is; the code
  // additionally opens the decision dialog — held by the store, shown when the
  // page displays this conversation (it names the conversation's model).
  const engineFailure = turnSnapshot.engineFailure;
  // Unloads asked from the GPU contention notice: the settings window's Unload button
  // reads the loaded model again after each.
  const [cardsFreed, setCardsFreed] = useState(0);
  const [models, setModels] = useState([]);
  // The models list and the conversation load independently; the orphan
  // check below only fires once each has resolved, so the "missing model"
  // state never flashes during the initial load.
  const [modelsLoaded, setModelsLoaded] = useState(false);
  // The conversation's model and settings (#609): one owner for the header,
  // the command popups and the send path. Hydrated from the conversation row,
  // every change saved as it is made.
  const conversationSettings = useConversationSettings(id);
  const { adopt, loadStamp, flush, changeModel } = conversationSettings;
  // The command being run (its popup is open), or null.
  const [openCommand, setOpenCommand] = useState(null);
  // The conversation could not be read: an error with a Retry, which runs
  // the load again (`loadAttempt`); the composer stays locked meanwhile.
  const [loadFailed, setLoadFailed] = useState(false);
  // The conversation no longer exists (its detail answered 404: an ephemeral
  // one deleted when it was left, a delete from another window): said, with
  // no Retry, and no error record, since it is what the user's own action
  // did. The composer stays locked.
  const [conversationGone, setConversationGone] = useState(false);
  const [loadAttempt, setLoadAttempt] = useState(0);
  // A backend restarted under this page (the inference-engine switch) was
  // gone for a while: what the page read meanwhile failed, and the answer it
  // cut was saved by the backend as it stopped (#817). Each time the new
  // backend is ready, the models and the conversation are read again.
  const backendReadyCount = useBackendReadyCount();
  // The first exchange's answer takes longer (the model loads cold): the
  // store derives it and clears it at the first stream event.
  const firstReplyPending = turnSnapshot.live?.firstReply ?? false;
  // An ephemeral conversation (#428): badged, never exported, never titled,
  // deleted when the route leaves it (EphemeralConversationGuard).
  const [ephemeral, setEphemeral] = useState(false);
  // The folder the conversation works in (#541), and whether it is there.
  const [folder, setFolder] = useState(null);
  const { missing: folderMissing, check: checkFolder } = useConversationFolder(id, folder);
  // The amber memory warning (1.1.2): the LATEST turn's `memory_warning`
  // stream event, or null. Transient by design — never persisted, never in
  // the message content — held per conversation by the turn store, cleared
  // by the next turn that carries none, when the page leaves the
  // conversation, and when its model changes.
  const memoryWarning = turnSnapshot.memoryWarning;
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
  // The conversation on screen now, for an answer that lands later; null once
  // the page is gone.
  const idRef = useRef(id);
  // In the layout phase: after the commit, before any effect of it reads it.
  useLayoutEffect(() => {
    idRef.current = id;
  }, [id]);
  useEffect(() => {
    idRef.current = id;
    return () => {
      idRef.current = null;
    };
  }, [id]);

  // "Edit this message" (1.5.0): the message whose inline composer is open,
  // `{rowId, initial}` (`initial` its record, read back for the composer), or
  // null; and the confirmation an edit or a regenerate waits on when another
  // message follows, `{run}` (what Confirm does), or null.
  const [editing, setEditing] = useState(null);
  const [confirming, setConfirming] = useState(null);
  // The page-local notices start over while rendering, so no render shows the
  // previous conversation's state under the new id; the usage epoch moves in
  // the effect.
  const [seenConversationId, setSeenConversationId] = useState(id);
  if (seenConversationId !== id) {
    setSeenConversationId(id);
    setOpenCommand(null);
    setLoadFailed(false);
    setConversationGone(false);
    setCommandNotice(null);
    setContextPanels([]);
    setEphemeral(false);
    setFolder(null);
    setEditing(null);
    setConfirming(null);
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
  // A ref, not state: the scroll handler updates it on every scroll event, and
  // reading it from the auto-scroll effect must NOT re-run that effect. As state
  // it did (the effect depended on it), so toggling it near the bottom snapped
  // the view back down and the user could not scroll freely.
  const userScrolledUpRef = useRef(false);
  // The ref's state twin, for the "back to the latest message" button: set
  // only by the debounced position check, so it never flickers mid-scroll.
  const [scrolledUp, setScrolledUp] = useState(false);
  // Another conversation opens at its own bottom: it does not inherit the
  // scrolled-up state of the previous one.
  const [scrollSeenId, setScrollSeenId] = useState(id);
  if (scrollSeenId !== id) {
    setScrollSeenId(id);
    setScrolledUp(false);
  }
  useEffect(() => {
    clearTimeout(scrollCheckTimerRef.current);
    userScrolledUpRef.current = false;
  }, [id]);
  // The pending 100 ms re-check of the scroll position. Held in a ref so that
  // sending a message can cancel it: a re-check that fires after the send
  // would mark the view as scrolled up again.
  const scrollCheckTimerRef = useRef(null);
  // The pending reset of the "copied" tick. Held in a ref so a second copy
  // restarts it and leaving the page cancels it.
  const copiedTimerRef = useRef(null);
  useEffect(() => () => clearTimeout(copiedTimerRef.current), []);

  // The `gpu_contention` notice says another app is taking the graphics card
  // NOW: while it shows, the cached contention state is polled about every
  // 10 s (a setTimeout chain), and the notice drops once the contention
  // ended (`active === false`; `null`, no reading, is not an end). The chain
  // pauses while the engine is busy (any conversation, the Arena) -- a turn's
  // end re-evaluates the notice -- and a failed poll keeps the notice. The
  // clear touches a gpu_contention notice only, never a warning of another
  // reason that replaced it meanwhile.
  const contentionShown = memoryWarning?.reason === "gpu_contention";
  // The contention notice goes: the contention ended, or the user freed the
  // graphics card (the notice's action unloaded the model; the next message
  // shows the reload state).
  const dropContentionNotice = useCallback(() => {
    clearMemoryWarning(id, { reason: "gpu_contention" });
  }, [id]);
  const cardFreed = useCallback(() => {
    dropContentionNotice();
    setCardsFreed((count) => count + 1);
  }, [dropContentionNotice]);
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

  useEffect(() => {
    if (!window.fsAPI?.readImageAsDataURL) return;
    // undefined = not yet attempted; [] = attempted but file gone; [...] = loaded
    const needsRestore = messages.some(
      (m) => m.images === undefined && /\[image_path:[^\]]+\]/.test(m.content)
    );
    if (!needsRestore) return;
    let cancelled = false;
    (async () => {
      const restored = await Promise.all(
        messages.map(async (m) => {
          if (m.images !== undefined || !/\[image_path:[^\]]+\]/.test(m.content)) return m;
          // Marker paths are percent-encoded by the backend; decode before
          // touching the filesystem.
          const paths = getImagePaths(m.content);
          const results = await Promise.all(
            paths.map((p) =>
              window.fsAPI.readImageAsDataURL(p).catch((error) => {
                // The message renders without this image: degraded, named.
                log.warn(`Could not reload the image attachment ${p}`, error);
                return null;
              })
            )
          );
          const images = results.filter((r) => r?.ok).map((r) => r.dataUrl);
          // Main refuses a file that is not an image or is over the size cap
          // (utils/imageReader.js); the message says so where the image would
          // be. A file that is simply gone keeps the plain placeholder.
          const imageRefusals = results
            .filter((r) => r && !r.ok && IMAGE_REFUSAL_KEYS[r.reason])
            .map((r) => r.reason);
          return { ...m, images, imageRefusals };
        })
      );
      if (!cancelled) setMessages(restored);
    })();
    return () => {
      cancelled = true;
    };
  }, [messages]);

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

  // The session-only image bytes of a turn the store ran (the data URLs the
  // user attached): the fetched row that covers that turn's user message
  // inherits them, so the picture never flickers away when the refetch
  // replaces the store's bubble (the disk restore would only bring it back a
  // beat later, and never in the same session for file-picked images). Only
  // the NEWEST row above the turn's baseline gets them: an older image-only
  // message with the same (empty) text never inherits another turn's image.
  const sessionImageRows = useCallback(
    (rows) => {
      const snapshot = getSnapshot(id);
      const decorated = new Map();
      const candidates = [
        snapshot.settled && {
          user: snapshot.settled.user,
          messageId: snapshot.settled.userMessageId,
          baselineRowId: snapshot.settled.baselineRowId,
        },
        snapshot.live && {
          user: snapshot.live.user,
          messageId: snapshot.live.userMessageId,
          baselineRowId: snapshot.live.baselineRowId,
        },
        // A queued message that slipped into either turn's answer.
        ...[snapshot.settled, snapshot.live].flatMap((turn) =>
          (turn?.injected ?? []).map((injected) => ({
            user: injected.user,
            messageId: injected.userMessageId,
            baselineRowId: turn.baselineRowId,
          }))
        ),
      ];
      for (const candidate of candidates) {
        if (!candidate?.user.images?.length) {
          continue;
        }
        let newest = null;
        for (const row of rows) {
          if (decorated.has(row.id) || !isNewRow(row, candidate.baselineRowId)) {
            continue;
          }
          if (rowMatches(row, "user", candidate.user.content, candidate.messageId)) {
            if (newest === null || row.id > newest.id) {
              newest = row;
            }
          }
        }
        if (newest) {
          decorated.set(newest.id, candidate.user.images);
        }
      }
      return decorated;
    },
    [id]
  );

  // Readers of the message rows take a sequence number when they start; only
  // the latest reader may write, so a slow older refetch never overwrites a
  // newer one with stale rows.
  const readSeqRef = useRef(0);
  // Reads of the rows in flight: a poll tick never starts one over another,
  // the sequence guard would drop the older read's rows.
  const readsInFlightRef = useRef(0);

  // The card this conversation waits on, as the backend has it now
  // (`pending_approval`): read after a gesture that may have refused it (a
  // model switch, a permission mode change, a compaction) or when the history
  // list says one waits that this window does not hold.
  const readPendingApproval = useCallback(async (conversationId) => {
    const since = approvalReadMark();
    try {
      const conversation = await apiClient.get(`/conversations/${conversationId}`);
      setPendingApproval(conversationId, conversation?.pending_approval ?? null, { since });
    } catch {
      // The API client recorded the failure; the card stays as it was.
    }
  }, []);

  const fetchMessages = useCallback(async () => {
    const seq = ++readSeqRef.current;
    readsInFlightRef.current += 1;
    // A card held here may have gone since (a compaction, another window).
    if (getSnapshot(id).pendingApproval) {
      readPendingApproval(id);
    }
    try {
      // The conversation list is the sidebar's: it reads it again itself
      // when a turn ends (Sidebar.jsx).
      const msgRes = await tracedFetch(`${API_BASE_URL}/conversations/${id}/fetch_messages`);
      const msgs = await msgRes.json();
      // The rows of a conversation the page has left (or a page that is
      // gone) land nowhere, and neither do the rows of a read that a newer
      // one has overtaken: they would replace fresher rows.
      if (idRef.current !== id || readSeqRef.current !== seq) return;
      // initialize starred state from backend
      const starredMap = {};
      msgs.forEach((m) => {
        if (m.starred) {
          starredMap[m.id] = true;
        }
      });
      setStarredIds(starredMap);
      const decoratedImages = sessionImageRows(msgs);
      setMessages((prev) => {
        const sameConv = loadedConvIdRef.current === id;
        return msgs.map((m, i) => ({
          ...m,
          images: (sameConv && prev[i]?.images) || decoratedImages.get(m.id) || m.images,
          imageRefusals: (sameConv && prev[i]?.imageRefusals) || m.imageRefusals,
        }));
      });
      loadedConvIdRef.current = id;
    } catch (err) {
      log.error("Failed to fetch the messages", err);
    } finally {
      readsInFlightRef.current -= 1;
    }
  }, [id, sessionImageRows, readPendingApproval]);

  // The installed models changed under this page: a download completed, or an
  // update (#560) moved this conversation to the new model, then deleted the
  // old one. The list and the conversation's model and settings are shown
  // together: apart, the model would read as missing in between.
  const { completionCount } = useDownloadModal();
  const completionSeenRef = useRef(completionCount);
  useEffect(() => {
    if (completionSeenRef.current === completionCount) return undefined;
    completionSeenRef.current = completionCount;
    let cancelled = false;
    const readModelAgain = async () => {
      const stamp = loadStamp();
      try {
        const [installed, conversation] = await Promise.all([
          apiClient.get("/llms/local"),
          apiClient.get(`/conversations/${id}`),
        ]);
        if (Array.isArray(installed)) setModels(installed);
        if (cancelled) return;
        // A setting saved meanwhile is newer than this row: read both again.
        if (!adopt(conversation, stamp)) {
          await readModelAgain();
          return;
        }
        // The move refuses the card that waits under the old model.
        if (getSnapshot(id).pendingApproval) fetchMessages();
      } catch {
        // The API client recorded the failure; the next step of the update,
        // or the next opening, reads again.
      }
    };
    readModelAgain();
    return () => {
      cancelled = true;
    };
  }, [id, completionCount, adopt, loadStamp, fetchMessages]);

  // The history list (the sidebar's) says a card waits here that this window
  // does not hold: read it.
  const { items: listedConversations } = useConversationList();
  useEffect(() => {
    const listed = listedConversations.find(
      (conversation) => String(conversation.id) === String(id)
    );
    if (listed?.approval_pending === true && !getSnapshot(id).pendingApproval) {
      readPendingApproval(id);
    }
  }, [id, listedConversations, readPendingApproval]);

  // The page's part of a turn: register the settings flush — a turn dispatched
  // for this conversation awaits it, so a change still within its save delay
  // is on the turn (the backend reads the stored values).
  useEffect(() => registerFlusher(id, flush), [id, flush]);

  // The conversation opens (or the backend is back): a message left in the
  // backend's queue that this window does not know shows again as waiting,
  // and is sent in its turn (the store reads the queue again at every turn
  // start too).
  useEffect(() => {
    reconcileQueue(id);
  }, [id, backendReadyCount]);

  // A turn ended for this conversation (on screen or while the user looked
  // elsewhere): read the DB rows again — the persisted turn covers the
  // store's tail — and refresh the sidebar's order and title.
  const endedSeenRef = useRef({ id, seq: turnSnapshot.endedSeq });
  useEffect(() => {
    const seen = endedSeenRef.current;
    endedSeenRef.current = { id, seq: turnSnapshot.endedSeq };
    if (seen.id !== id || seen.seq === turnSnapshot.endedSeq) {
      return;
    }
    // Context is usable again once the turn is over (like Model): a snapshot
    // taken while it streamed would describe a request already sent.
    clearContextPanels();
    fetchMessages();
  }, [id, turnSnapshot.endedSeq, fetchMessages, clearContextPanels]);

  // The refetch covered the settled turn (#303): the store may forget it.
  // Only rows newer than the turn's baseline count — an old identical row
  // never releases it. A transient settled turn (the backend persisted
  // nothing: a refused request) has no row to wait for — the first refetch
  // that lands after it releases it.
  const settledSeenRef = useRef({ turnId: null, rows: null });
  useEffect(() => {
    const settled = turnSnapshot.settled;
    if (!settled) {
      settledSeenRef.current = { turnId: null, rows: null };
      return;
    }
    if (settledSeenRef.current.turnId !== settled.turnId) {
      settledSeenRef.current = { turnId: settled.turnId, rows: messages };
    }
    if (settled.transient) {
      if (settledSeenRef.current.rows !== messages) {
        acknowledgeSettled(id);
      }
      return;
    }
    if (settledCoveredBy(messages, settled)) {
      acknowledgeSettled(id);
    }
  }, [messages, turnSnapshot.settled, id]);

  // A turn stopped before its first word settles here as soon as the stream
  // is cut, while the backend writes the interrupted answer only once it sees
  // the disconnect (the load, if one runs, goes on in the background): the
  // refetch at the turn's end can land before that write, and nothing else
  // refetches then. While a settled turn (one that persisted something) has
  // no covering assistant row yet, the rows are read again on a bounded
  // backoff, through the same guarded refetch, until a row covers it.
  const settledForPoll = turnSnapshot.settled;
  // Only a turn the backend named the question of (`turn` event) that did
  // not end with `done` can still get an answer row written later.
  const awaitedSettledTurnId =
    settledForPoll &&
    !settledForPoll.transient &&
    !settledForPoll.completed &&
    settledForPoll.userMessageId !== null &&
    !settledCoveredBy(messages, settledForPoll)
      ? settledForPoll.turnId
      : null;
  const awaitedUserMessageId = settledForPoll?.userMessageId ?? null;
  useEffect(() => {
    if (awaitedSettledTurnId === null) {
      return undefined;
    }
    const startedAt = Date.now();
    let attempt = 0;
    let timer = null;
    const schedule = () => {
      const delay = SETTLED_POLL_DELAYS_MS[Math.min(attempt, SETTLED_POLL_DELAYS_MS.length - 1)];
      timer = setTimeout(() => {
        if (Date.now() - startedAt > SETTLED_POLL_GIVE_UP_MS) {
          log.warn(
            `Conversation ${id}: the answer row of the turn of message ${awaitedUserMessageId} did not appear, no longer waiting`
          );
          return;
        }
        if (readsInFlightRef.current === 0) {
          attempt += 1;
          fetchMessages();
        }
        schedule();
      }, delay);
    };
    schedule();
    return () => clearTimeout(timer);
  }, [id, awaitedSettledTurnId, awaitedUserMessageId, fetchMessages]);

  // A turn starts (sent here, or a queued one the store dispatched): the
  // /context panels describe a request that is now sent, so they go. Applied
  // while rendering, like the conversation-switch resets above; the epoch
  // moves in the effect.
  const liveTurnId = turnSnapshot.live?.turnId ?? null;
  // The live turn's user message: the store's bubble, or the persisted row
  // that already covers it.
  const liveUserMessageId = turnSnapshot.live?.userMessageId ?? null;
  const isLiveUserMessage = (msg) =>
    liveTurnId !== null &&
    (msg.id === `turn-${liveTurnId}-user` ||
      (liveUserMessageId !== null && msg.id === liveUserMessageId));
  const [seenTurnId, setSeenTurnId] = useState(liveTurnId);
  if (seenTurnId !== liveTurnId) {
    setSeenTurnId(liveTurnId);
    if (liveTurnId) {
      setContextPanels([]);
    }
  }
  useEffect(() => {
    if (liveTurnId) {
      contextEpochRef.current += 1;
    }
  }, [liveTurnId]);

  // The turn failed for a reason the app can act on: the dialog takes the
  // screen and the keyboard, so a command popup open meanwhile closes first.
  const [seenFailure, setSeenFailure] = useState(engineFailure);
  if (seenFailure !== engineFailure) {
    setSeenFailure(engineFailure);
    if (engineFailure) {
      setOpenCommand(null);
    }
  }

  // Load conversation data when ID changes. It always runs: the old thread is
  // never shown under the new URL, whatever turn runs where (the store's tail
  // carries the live bubbles; the fetched rows are this conversation's own).
  // It runs again on Retry (`loadAttempt`) and when a restarted backend is
  // ready (`backendReadyCount`), which clears an error the restart caused.
  useEffect(() => {
    if (!id) {
      return;
    }

    // A load the page has moved on from (another conversation, a new run of
    // this effect) lands nowhere: its rows belong to what was shown then.
    let cancelled = false;

    const loadConversationData = async () => {
      const seq = ++readSeqRef.current;
      const approvalsSince = approvalReadMark();
      try {
        // A row older than a save or a /model made while it loads is dropped,
        // and so is a row of a conversation the page has left.
        const stamp = loadStamp();
        const [msgRes, convDetailRes] = await Promise.all([
          tracedFetch(`${API_BASE_URL}/conversations/${id}/fetch_messages`),
          tracedFetch(`${API_BASE_URL}/conversations/${id}`),
        ]);

        const msgs = await msgRes.json();
        if (cancelled) return;

        // Load messages — unless a newer read has overtaken this one.
        if (readSeqRef.current === seq) {
          const starredMap = {};
          msgs.forEach((m) => {
            if (m.starred) {
              starredMap[m.id] = true;
            }
          });
          setStarredIds(starredMap);
          const decoratedImages = sessionImageRows(msgs);
          setMessages((prev) => {
            const sameConv = loadedConvIdRef.current === id;
            return msgs.map((m, i) => ({
              ...m,
              images: (sameConv && prev[i]?.images) || decoratedImages.get(m.id) || m.images,
              imageRefusals: (sameConv && prev[i]?.imageRefusals) || m.imageRefusals,
            }));
          });
          loadedConvIdRef.current = id;
        }

        // Load the conversation's model and settings. `max_tokens` is
        // deliberately not read: the output budget is computed backend-side
        // from the running context window. llm_id can be null after the
        // model was deleted (conversations survive, no auto-fallback, #225);
        // the orphan check below decides whether to block the composer.
        if (!convDetailRes.ok) {
          // Gone only when the backend says this conversation is not found:
          // any other 404 (a route an older backend does not serve) is a
          // failure, with its Retry.
          const answer = await responseError(convDetailRes);
          if (convDetailRes.status === 404 && answer.code === "CONVERSATION_NOT_FOUND") {
            log.info(`Conversation ${id} no longer exists (HTTP 404)`);
            if (cancelled) return;
            setLoadFailed(false);
            setConversationGone(true);
            return;
          }
          throw new Error(`Conversation ${id} could not be read (HTTP ${convDetailRes.status})`);
        }
        const conversation = await convDetailRes.json();
        if (cancelled) return;
        adopt(conversation, stamp);
        // The card the conversation waits on, if any: kept across a reload
        // or a closed window.
        setPendingApproval(id, conversation.pending_approval ?? null, { since: approvalsSince });
        if (conversation.ephemeral) markEphemeral(id);
        setEphemeral(Boolean(conversation.ephemeral));
        setFolder(conversation.folder ?? null);
        setLoadFailed(false);
      } catch (err) {
        log.error("Failed to load the conversation", err);
        if (cancelled) return;
        setLoadFailed(true);
      }

      // Second read: initialize the starred state on the initial load (and
      // re-check the rows once the settings row above was adopted).
      try {
        const msgs = await apiClient.get(`/conversations/${id}/fetch_messages`);
        if (cancelled || readSeqRef.current !== seq) return;
        const starredMap = {};
        msgs.forEach((m) => {
          if (m.starred) {
            starredMap[m.id] = true;
          }
        });
        setStarredIds(starredMap);
        const decoratedImages = sessionImageRows(msgs);
        setMessages((prev) => {
          const sameConv = loadedConvIdRef.current === id;
          const imagesByContent = sameConv
            ? new Map(prev.filter((m) => m.images?.length > 0).map((m) => [m.content, m.images]))
            : new Map();
          return msgs.map((m) => ({
            ...m,
            images: imagesByContent.get(m.content) || decoratedImages.get(m.id) || m.images,
          }));
        });
        loadedConvIdRef.current = id;
      } catch (err) {
        log.error("Failed to fetch messages", err);
      }
    };

    loadConversationData();
    return () => {
      cancelled = true;
    };
  }, [id, adopt, loadStamp, loadAttempt, backendReadyCount, sessionImageRows]);

  const retryLoad = () => {
    setLoadFailed(false);
    setLoadAttempt((n) => n + 1);
  };

  // Detect when user manually scrolls
  useEffect(() => {
    const scrollContainer = scrollRef.current;
    if (!scrollContainer) {
      return;
    }

    let lastScrollTop = scrollContainer.scrollTop;

    const handleScroll = () => {
      const currentScrollTop = scrollContainer.scrollTop;

      // If user scrolled up (not down), immediately stop auto-scrolling
      if (currentScrollTop < lastScrollTop) {
        userScrolledUpRef.current = true;
      }

      lastScrollTop = currentScrollTop;

      // Clear any pending timeout
      clearTimeout(scrollCheckTimerRef.current);

      // Wait a bit before checking position to avoid false positives during auto-scroll
      scrollCheckTimerRef.current = setTimeout(() => {
        const { scrollTop, scrollHeight, clientHeight } = scrollContainer;
        const isAtBottom = scrollHeight - scrollTop - clientHeight < 100; // Increased threshold to 100px

        // Only mark as scrolled up if user is significantly away from bottom
        userScrolledUpRef.current = !isAtBottom;
        setScrolledUp(!isAtBottom);
      }, 100); // Small delay to debounce
    };

    scrollContainer.addEventListener("scroll", handleScroll);
    return () => {
      clearTimeout(scrollCheckTimerRef.current);
      scrollContainer.removeEventListener("scroll", handleScroll);
    };
  }, []);

  // "Back to the latest message": go to the bottom and follow the answer again.
  const backToBottom = () => {
    clearTimeout(scrollCheckTimerRef.current);
    userScrolledUpRef.current = false;
    setScrolledUp(false);
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  };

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
  }, [contextPanels.length, compactingHere]);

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
  }, []);

  // The thread the page renders: the fetched DB rows, then the turn store's
  // tail (reattach shows the text accumulated while the page was elsewhere,
  // and the stream keeps growing it).
  const displayedMessages = useMemo(
    () => [
      ...withoutResumedRow(
        withoutReplacedRows(messages, turnSnapshot.hidden),
        resumedRowIdOf(turnSnapshot, messages)
      ),
      ...turnTail(turnSnapshot, messages),
    ],
    [messages, turnSnapshot]
  );

  // The separator of the last automatic compaction moves above the first
  // message it kept (`keptFromSeparator`): what is above it is the summarized
  // part, and that message, the one of the turn the compaction fired in,
  // stays editable. Read over the whole thread, the store's bubbles
  // included, so it is in place while the turn still streams.
  const movedSeparator = useMemo(() => keptFromSeparator(displayedMessages), [displayedMessages]);

  // Auto-scroll only when the user hasn't scrolled up. It follows the
  // rendered list — the store's tail changes on every flush — so coming back
  // to a streaming conversation lands at the bottom too.
  useEffect(() => {
    if (scrollRef.current && !userScrolledUpRef.current) {
      scrollRef.current.scrollTo({
        top: scrollRef.current.scrollHeight,
        behavior: "smooth",
      });
    }
  }, [displayedMessages]);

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

  // Toggle star state optimistically, then reconcile with the server.
  const toggleStar = async (msgId) => {
    const isStarred = starredIds[msgId];
    const url = `${API_BASE_URL}/conversations/${isStarred ? "unstar_message" : "star_message"}`;
    // Optimistic: flip immediately so the star responds on click.
    setStarredIds((prev) => ({ ...prev, [msgId]: !isStarred }));
    try {
      const res = await tracedFetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message_id: msgId }),
      });
      // fetch only rejects on network errors — a non-ok status is also a failure.
      if (!res.ok) {
        throw new Error(`star toggle failed with status ${res.status}`);
      }
    } catch (err) {
      // Rollback must stay SILENT (owner decision, #136): no toast, no modal —
      // a star is low-stakes, so the only trace is this debug-level log line.
      setStarredIds((prev) => ({ ...prev, [msgId]: isStarred }));
      log.debug("Star toggle failed, reverting optimistic update", err);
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

  // "Open the folder" (#541): the conversation's work folder in the OS file
  // manager. Resolves false when it does not exist yet (it is made at the
  // agent's first file), "missing" when the folder the user chose is gone.
  const openWorkFolder = useCallback(async () => {
    const answer = await window.workdirAPI?.open(Number(id));
    if (!answer?.opened && answer?.chosen) {
      checkFolder();
      return "missing";
    }
    return Boolean(answer?.opened);
  }, [id, checkFolder]);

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
        setLoadAttempt((n) => n + 1);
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
        setLoadAttempt((n) => n + 1);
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

  // The card's four answers: a turn of the conversation (the store's), which
  // continues the paused answer whose trace holds the card.
  const decideApproval = (msg, approvalId, answer, reason) => {
    if (!answerApproval(id, { approvalId, answer, reason, priorTrace: msg.trace ?? [] })) {
      // Not the card waiting (answered elsewhere meanwhile): read it again.
      fetchMessages();
    }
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

  // The rows a regenerate replaced stay hidden until a refetch holds its
  // rewritten question, whatever turn settled meanwhile.
  const hiddenNewUserId = turnSnapshot.hidden?.newUserId ?? null;
  useEffect(() => {
    if (hiddenNewUserId !== null) {
      coverRegenerate(
        id,
        messages.map((m) => m.id)
      );
    }
  }, [messages, hiddenNewUserId, id]);

  // What the messages offer (1.5.0, utils/messageGestures.js): "Edit this
  // message" on every message of the user, "Regenerate the answer" on every
  // answer (and on a message without one), "Delete" on the last exchange;
  // never in the summarized part. None of them while this conversation has a
  // turn live, settling, waiting or being taken back, a rewrite's old rows
  // still out of the thread, or a /compact running: the persisted rows are
  // then not the whole conversation. A turn that failed with nothing
  // persisted (a 503, a reused turn id) leaves its red bubble in the tail as
  // a settled turn: nothing is offered until a refetch releases it -- the
  // user resends. Edit and Regenerate need the conversation's model; the
  // take-back loads none.
  const gesturesOpen = !(
    turnSnapshot.live ||
    turnSnapshot.settled ||
    turnSnapshot.retracting ||
    turnSnapshot.takingBack ||
    turnSnapshot.hidden ||
    turnSnapshot.queue.length > 0 ||
    compactingHere
  );
  const gestures = useMemo(
    () => (gesturesOpen ? messageGestures(messages) : new Map()),
    [gesturesOpen, messages]
  );
  const rewritesOpen = gesturesOpen && !isModelOrphaned;
  // An edit or a regenerate waiting its turn behind another conversation's:
  // its line says so under the message (an edit) or the answer (a
  // regenerate) it rewrites from, and can cancel it (Stop and Escape do too).
  const pendingRewrite = turnSnapshot.queue.find((queued) => queued.regenerate || queued.edit);
  const pendingRewriteRowId = (() => {
    if (!pendingRewrite) return null;
    const at = messages.findIndex((m) => m.id === pendingRewrite.rewriteOf);
    if (pendingRewrite.regenerate && messages[at + 1] && messages[at + 1].sender !== "user") {
      return messages[at + 1].id;
    }
    return pendingRewrite.rewriteOf;
  })();
  const cancelPendingRewrite = () => {
    const edits = cancelQueuedRewrite(id);
    if (edits.length > 0) queueRestore(id, composerContentOf(edits));
  };

  // The newest persisted row: only rows a turn itself creates may cover its
  // bubbles (#303), and a rewrite's old rows end there.
  const newestRowId = () =>
    Math.max(0, ...messages.map((m) => (typeof m.id === "number" ? m.id : 0)));

  // An edit or a regenerate drops the messages after its source message:
  // when another message of the user follows, the one generic confirmation
  // asks first (the same for both gestures, naming nothing); the last
  // message, or the last answer, asks nothing.
  const confirmIfFollowed = (sourceRowId, run) => {
    if (anotherMessageFollows(messages, sourceRowId)) {
      setConfirming({ run });
    } else {
      run();
    }
  };
  const confirmDropFollowing = () => {
    const pending = confirming;
    setConfirming(null);
    pending?.run();
  };

  // The view follows the new answer, wherever the rewritten message was.
  const followNewTurn = () => {
    clearTimeout(scrollCheckTimerRef.current);
    userScrolledUpRef.current = false;
    setScrolledUp(false);
    clearContextPanels();
    setCommandNotice(null);
    clearRegenerateNotice(id);
    clearEditNotice(id);
  };

  const regenerateAnswer = (sourceRowId) => {
    const row = messages.find((m) => m.id === sourceRowId);
    if (!row || !rewritesOpen || approvalWaiting) {
      return;
    }
    confirmIfFollowed(row.id, () => {
      followNewTurn();
      regenerateTurn(id, {
        userMessageId: row.id,
        question: row.content,
        images: row.images ?? [],
        attachmentNames: row.attachmentNames?.length
          ? row.attachmentNames
          : getAttachmentNames(row.content),
        baselineRowId: newestRowId(),
      });
    });
  };

  // "Edit this message": its record (the words as typed, its images read
  // again from their files, its documents) prefills the inline composer.
  const openEditor = async (row) => {
    if (approvalWaiting) return;
    const conversationId = id;
    const initial = await readMessageRecord(row);
    if (idRef.current !== conversationId) return;
    setEditing({ rowId: row.id, initial });
  };
  const submitEdit = (content) => {
    const rowId = editing?.rowId;
    if (rowId === undefined || rowId === null || !rewritesOpen) {
      return;
    }
    confirmIfFollowed(rowId, () => {
      setEditing(null);
      followNewTurn();
      editTurn(id, {
        editOfMessageId: rowId,
        question: content.question,
        images: content.images,
        imagePaths: content.imagePaths,
        attachments: content.attachments,
        baselineRowId: newestRowId(),
      });
    });
  };
  // Cancel or Escape: the composer closes and the focus goes back to the
  // message's Edit button (after the render that shows it again).
  const refocusEditRef = useRef(null);
  const closeEditor = () => {
    refocusEditRef.current = editing?.rowId ?? null;
    setEditing(null);
  };
  useEffect(() => {
    const rowId = refocusEditRef.current;
    if (editing !== null || rowId === null) return;
    refocusEditRef.current = null;
    document
      .querySelector(`[data-testid="message"][data-row-id="${rowId}"] [data-testid="message-edit"]`)
      ?.focus();
  }, [editing]);
  // The edited message left the thread (taken back, rewritten elsewhere):
  // its composer closes. One that is no longer editable (in the summarized
  // part after a compaction, or while the conversation is busy) stays open,
  // Send disabled.
  const editingRowId = editing?.rowId ?? null;
  const editingGone = editingRowId !== null && !messages.some((m) => m.id === editingRowId);
  if (editingGone) {
    setEditing(null);
  }

  // A rewrite that wrote nothing (refused, or never answered): the old rows
  // are back and the notice says why, in the interface language (an edit's
  // content is back in the composer). It is the store's until the user
  // closes it, sends or leaves.
  const regenerateNotice = turnSnapshot.regenerateNotice
    ? errorNotice(`chat:regenerate.${turnSnapshot.regenerateNotice}`)
    : null;
  const editNotice = turnSnapshot.editNotice
    ? errorNotice(`chat:edit.${turnSnapshot.editNotice}`)
    : null;
  useEffect(
    () => () => {
      clearRegenerateNotice(id);
      clearEditNotice(id);
    },
    [id]
  );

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
  useStopOnEscape(liveHere || Boolean(pendingRewrite) || approvalWaiting, handleStop);

  // Take back my message (1.4.0): the live turn is aborted and its exchange
  // removed, and the composer gets the message back with its images and
  // documents, followed by the messages that slipped into its answer (removed
  // with it) and the messages queued behind it, in order and above anything
  // typed meanwhile. Whatever the backend answers, nothing typed is
  // lost: a refusal or a lost connection only adds a notice.
  const handleTakeBack = async () => {
    const conversationId = id;
    const result = await retractTurn(conversationId, liveTurnId);
    if (!result) return;
    // The backend deleted a pasted image's file with the exchange: it comes
    // back with an empty path and the composer saves it again from its
    // bytes. When nothing was removed the file is still there, so the path
    // stays; an image picked from disk is never the backend's to delete. The
    // store does the same for the messages that slipped into the answer
    // (removed with it); the messages still queued keep their files.
    const user = result.removed ? withoutPastedImageFiles(result.user) : result.user;
    // Queued for the conversation's composer, whichever instance is alive
    // when this answer arrives (the user may have left and come back).
    queueRestore(conversationId, composerContentOf([user, ...result.injected, ...result.queued]));
    if (result.failed && String(idRef.current) === String(conversationId)) {
      setCommandNotice(errorNotice("chat:message.takeBackFailed"));
    }
  };

  // "Delete" on the last exchange once its turn has ended (1.5.0): the
  // backend removes the last message and everything after it, by the
  // message's turn name, and the composer gets the message back from its
  // record -- read BEFORE the removal, which deletes a pasted image's file.
  // Repeated, it unpicks the conversation from the end, up to the summarized
  // part. A refusal leaves the thread as it is and says why; a request the
  // backend did not confirm hands the message back all the same (nothing
  // typed is lost) and says so; a backend that removed nothing (the exchange
  // was already gone, the thread read again shows it) hands nothing back.
  // One take-back at a time per conversation, from its click on: the record's
  // read comes before the store's own gate.
  const takingBackRef = useRef(new Set());
  const handleTakeBackLast = async ({ clientTurnId, sourceRowId }) => {
    const row = messages.find((m) => m.id === sourceRowId);
    const conversationId = String(id);
    if (!row || takingBackRef.current.has(conversationId)) return;
    takingBackRef.current.add(conversationId);
    try {
      const content = await readMessageRecord(row);
      const result = await takeBackLastTurn(conversationId, {
        clientTurnId,
        fromRowId: sourceRowId,
      });
      if (!result) return;
      const here = String(idRef.current) === String(conversationId);
      if (result.refused) {
        if (here) setCommandNotice(errorNotice(`chat:takeBackRefused.${result.refused}`));
        return;
      }
      if (!result.removed && !result.failed) return;
      // As for a live take-back: a pasted image's file went with the
      // exchange, so it comes back with no path and the composer saves it
      // again from its bytes; a picked file is never the backend's to delete.
      const user = result.removed ? withoutPastedImageFiles(content) : content;
      queueRestore(conversationId, composerContentOf([user]));
      if (result.failed && here) {
        setCommandNotice(errorNotice("chat:message.takeBackFailed"));
      }
    } finally {
      takingBackRef.current.delete(conversationId);
    }
  };

  // A queued message comes back into the composer to be edited (a click on
  // it, or Arrow Up in an empty composer for the last one): it leaves the
  // queue, and lands above anything typed, like every restore, unless the
  // backend says it slipped into the answer meanwhile.
  const pullBackQueued = (turnId) => {
    returnQueuedItem(id, turnId);
  };
  const recallLastQueued = () => returnLastQueued(id);

  const sendMessage = (question, images = [], imagePaths = [], attachmentPaths = []) => {
    // Sending is the user's return to the bottom: the view follows the
    // answer again, and a pending scroll re-check must not undo that.
    clearTimeout(scrollCheckTimerRef.current);
    userScrolledUpRef.current = false;
    setScrolledUp(false);
    clearContextPanels();
    setCommandNotice(null);
    clearRegenerateNotice(id);
    clearEditNotice(id);
    sendTurn(id, {
      question,
      images,
      imagePaths,
      attachments: attachmentPaths,
      // The newest persisted row the page knows of: only rows the turn
      // itself creates may cover its bubbles (#303).
      baselineRowId: Math.max(0, ...messages.map((m) => (typeof m.id === "number" ? m.id : 0))),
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
            folder={folder}
            folderMissing={folderMissing}
            onOpenFolder={openWorkFolder}
            saveFailed={conversationSettings.saveFailed}
          />
        </div>

        <div
          ref={scrollRef}
          className="flex-1 overflow-y-auto px-10 pt-10 pb-4"
          style={{
            scrollbarWidth: "none",
            msOverflowStyle: "none",
          }}
        >
          <style>{HIDE_SCROLLBAR_CSS}</style>
          <div className="flex flex-col gap-6">
            {displayedMessages.map((msg) => {
              const isUser = msg.sender === "user";
              const isError = !isUser && msg.content.includes(ERROR_SENTINEL);
              const alignmentClass = alignmentClassFor(isUser);
              const bubbleClass = bubbleClassFor(isUser, isError);

              // Reasoning/trace strip (#90): only for assistant turns that carried
              // thinking or tool activity, never for error turns (their persisted
              // trace holds compactions and the failure's cause only). `traceLive` is true while the strip
              // is the only content (streaming, no answer yet) -> expanded; it
              // flips false on the first answer event -> auto-collapse, and true
              // again when that text was narration the model retracted to call
              // a tool (#297) -> the strip opens again. Blank text is no answer
              // yet: many models write a line break before a tool call.
              const hasAnswerText = !!msg.content.trim();
              const traceEvents = !isUser ? msg.trace : null;
              const showTrace = !isUser && !isError && hasStripEvents(traceEvents);
              const traceLive = showTrace && !!msg.streaming && !hasAnswerText;
              // Where a compaction took over (#614): separators above the
              // strip and the bubble, error turns included; a /compact run
              // saved on this answer (#585) below it. The last automatic one
              // sits above the first message it kept instead, when that
              // message is on screen (`movedSeparator`). A marker a
              // truncation parked on a message of the user is drawn there.
              const movedHere = movedSeparator?.carrierRowId === msg.id;
              const compactions = [
                ...(movedSeparator?.aboveRowId === msg.id ? [movedSeparator.event] : []),
                ...automaticCompactions(msg.trace).filter(
                  (event) => !movedHere || event !== movedSeparator.event
                ),
              ];
              const manualRuns = manualCompactions(msg.trace);
              // What this message offers (1.5.0): see `gestures` above.
              const offered = gestures.get(msg.id);
              const offersEdit = isUser && rewritesOpen && Boolean(offered?.edit);
              const regenerateFrom = rewritesOpen ? (offered?.regenerate ?? null) : null;
              const takeBackOffer = offered?.takeBack ?? null;
              const isEditing = editingRowId !== null && msg.id === editingRowId;
              // The rows a take-back in flight removes stay, dimmed, until the
              // backend answers.
              const dimmedByTakeBack =
                turnSnapshot.takingBack !== null &&
                typeof msg.id === "number" &&
                msg.id >= turnSnapshot.takingBack.fromRowId;

              // Show TypingIndicator on the streaming assistant bubble before
              // its first content, but not once the live trace strip has taken
              // over the pre-answer wait.
              const showTypingIndicator =
                !isUser &&
                !!msg.streaming &&
                !hasAnswerText &&
                !showTrace &&
                !msg.reloading &&
                !msg.compacting;
              // The model is being reloaded after the memory brake or the idle
              // timeout unloaded it: its own state, independent of the content (a notice the
              // backend streamed as answer text may already be there).
              const showReload = !isUser && !!msg.reloading;
              // A compaction is pending in the turn: the same slot, whatever
              // the strip shows (a later model call of the turn can compact).
              // Its text only while the summary is being written.
              const showCompacting = !isUser && !!msg.compacting;
              const showCompactingText = showCompacting && msg.compacting === "during";

              // Attached images (this session) render in their OWN panel,
              // separate from the text bubble. `displayText` is the readable
              // text with internal attachment markers stripped.
              const hasImages = isUser && msg.images?.length > 0;
              // Attached documents (#492): the live turn carries their names,
              // a reloaded one recovers them from the stored [file_path:...]
              // markers. Either way only names are shown - the extracted text
              // was a one-turn ingredient, never persisted content.
              const attachmentNames = isUser
                ? msg.attachmentNames?.length
                  ? msg.attachmentNames
                  : getAttachmentNames(msg.content)
                : [];
              const hasAttachments = attachmentNames.length > 0;
              // An unexpected failure (#615): its headline is the interface
              // language's, whatever the stored English line; its trace holds
              // the cleaned cause behind Details. A turn stored before it
              // existed has the headline only.
              const failureDetail = isError ? errorDetailOf(msg.trace) : null;
              const failureHeadline =
                isError && isGenericFailure(msg.content, msg.trace)
                  ? t("chat:errors.generationFailed")
                  : undefined;
              // A curated turn (#690) and the notes that open an answer
              // (#764): their sentences in the interface language, from the
              // kinds the trace carries, in place of the stored English
              // lines; a turn without them shows as stored.
              // A turn stopped before the model wrote a word: its stored line
              // gives way to the muted "Answer interrupted" label, in place
              // of the answer bubble; the notes that opened it stay (and are
              // all the copy action takes: the label is not the answer).
              const interrupted =
                isUser || isError ? null : splitInterruptedAnswer(msg.content, msg.trace);
              const isInterrupted = !!interrupted?.interrupted;
              // An answer paused on a permission card shows the card alone.
              const onlyPermissions = !isUser && answerIsOnlyPermissions(msg);
              const content = isUser
                ? msg.content
                : onlyPermissions
                  ? ""
                  : withCuratedTurn(
                      withNotices(
                        isInterrupted ? interrupted.content : withoutApprovalMarker(msg.content),
                        msg.trace
                      ),
                      msg.trace
                    );
              const displayText = getDisplayContent(content, failureHeadline);
              const userNotices = isUser ? answerNoticesOf(msg.trace) : [];
              const waitsToRewrite = pendingRewriteRowId !== null && msg.id === pendingRewriteRowId;
              // A message waiting its turn: its own bubble, which a click (or
              // Enter / Space) brings back into the composer.
              if (msg.queuedTurnId) {
                return (
                  <QueuedMessage
                    key={msg.id}
                    text={displayText}
                    images={msg.images ?? []}
                    attachmentNames={attachmentNames}
                    bubbleClassName={bubbleClass}
                    onPullBack={() => pullBackQueued(msg.queuedTurnId)}
                    queueId={msg.queueId}
                  />
                );
              }

              return (
                <div
                  key={msg.id}
                  // What the end-to-end suite reads of a message
                  // (frontend/e2e/README.md): who wrote it, its stored row
                  // (none while it is only the store's), and its state.
                  data-testid="message"
                  data-sender={isUser ? "user" : "assistant"}
                  data-row-id={typeof msg.id === "number" ? msg.id : undefined}
                  data-streaming={Boolean(msg.streaming)}
                  data-error={isError}
                  data-interrupted={isInterrupted}
                  data-curated-kind={isUser ? undefined : curatedErrorOf(msg.trace)?.kind}
                  aria-busy={msg.retracting || dimmedByTakeBack || undefined}
                  className={`group flex flex-col mb-2 ${alignmentClass} ${msg.retracting || dimmedByTakeBack ? "opacity-60" : ""}`}
                >
                  {compactions.length > 0 && <CompactionMarker events={compactions} />}
                  {showTrace && (
                    <TraceStrip
                      events={traceEvents}
                      live={traceLive}
                      onOpenFolder={openWorkFolder}
                    />
                  )}
                  {/* Permission requests and the calls that ran without one,
                      in the answer at their place in its trace. */}
                  {!isUser && (
                    <PermissionEvents
                      trace={msg.trace}
                      pendingApprovalId={turnSnapshot.pendingApproval?.approval_id ?? null}
                      decidingApprovalId={turnSnapshot.deciding}
                      streaming={Boolean(msg.streaming)}
                      failed={turnSnapshot.approvalFailed}
                      onDecide={(approvalId, answer, reason) =>
                        decideApproval(msg, approvalId, answer, reason)
                      }
                    />
                  )}
                  {/* Edit this message: the inline composer takes the place
                      of the message's images, documents and bubble. */}
                  {isEditing && (
                    <InlineMessageEditor
                      initial={editing.initial}
                      onSend={submitEdit}
                      onCancel={closeEditor}
                      sendDisabled={!offersEdit || approvalWaiting}
                    />
                  )}
                  {/* Attached images: their OWN glass panel (chat-header
                      material), a sibling of the text bubble, not nested in it. */}
                  {!isEditing && hasImages && (
                    <div
                      className={[
                        "mb-2 w-fit max-w-[75%] rounded-2xl p-2",
                        "border border-white/10",
                        "bg-[rgba(22,40,36,0.45)] backdrop-blur-[18px] saturate-[1.4]",
                      ].join(" ")}
                    >
                      <div className="flex flex-wrap gap-2">
                        {msg.images.map((src, i) => (
                          <img
                            key={i}
                            src={src}
                            alt={t("chat:message.attachmentAlt", { index: i + 1 })}
                            className="max-h-64 max-w-full rounded-xl border border-white/10"
                          />
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Attached documents: a chip per file, above the bubble. */}
                  {!isEditing && hasAttachments && (
                    <div className="mb-2 flex w-fit max-w-[75%] flex-wrap gap-2">
                      {attachmentNames.map((name, i) => (
                        <span
                          key={`${name}-${i}`}
                          className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--line)] px-2 py-0.5 text-xs text-[var(--ink-faint)]"
                        >
                          <FileText className="h-3.5 w-3.5 shrink-0" />
                          <span className="truncate max-w-[16rem]">{name}</span>
                        </span>
                      ))}
                    </div>
                  )}

                  {/* Text bubble. Skipped for an attachment-only user message so
                      no empty bubble shows beneath the picture or the chips. */}
                  {/* An interrupted answer with nothing before its line has
                      no bubble: the label below takes its place. */}
                  {!isEditing &&
                    !(isInterrupted && !displayText) &&
                    !onlyPermissions &&
                    ((!hasImages && !hasAttachments) ||
                      displayText ||
                      msg.imageRefusals?.length > 0 ||
                      showTypingIndicator) && (
                      <div
                        data-testid="message-bubble"
                        className={`break-words w-fit max-w-[75%] p-4 rounded-2xl overflow-wrap break-word ${bubbleClass}`}
                      >
                        {showTypingIndicator ? (
                          <div className="flex flex-col gap-2">
                            <div className="flex items-start pt-1">
                              <TypingIndicator size={8} className="-mt-1" />
                            </div>
                            {firstReplyPending && (
                              <div className="text-xs text-gray-400 italic mt-1">
                                {t("chat:message.firstReplyHint")}
                              </div>
                            )}
                          </div>
                        ) : isUser || msg.content.includes(ERROR_SENTINEL) ? (
                          // Keep user messages and error messages as plain text.
                          <div className="flex flex-col gap-2">
                            {/* Reloaded sessions without image bytes: placeholder
                              markers, only when there are no real images above. */}
                            {msg.imageRefusals?.map((reason, i) => (
                              <span
                                key={`refused-${i}`}
                                className="inline-flex items-center gap-1 text-xs text-[var(--ink-faint)] border border-[var(--line)] rounded px-2 py-0.5 w-fit"
                              >
                                {t(IMAGE_REFUSAL_KEYS[reason])}
                              </span>
                            ))}
                            {!hasImages &&
                              (() => {
                                const fallbackCount =
                                  (msg.content.match(/\[image\]|\[image_path:[^\]]*\]/g) || [])
                                    .length - (msg.imageRefusals?.length || 0);
                                return Array.from(
                                  { length: Math.max(0, fallbackCount) },
                                  (_, i) => (
                                    <span
                                      key={i}
                                      className="inline-flex items-center gap-1 text-xs text-[var(--ink-faint)] border border-[var(--line)] rounded px-2 py-0.5 w-fit"
                                    >
                                      {t("chat:message.imagePlaceholder")}
                                    </span>
                                  )
                                );
                              })()}
                            {displayText && (
                              <pre className="whitespace-pre-wrap font-sans">{displayText}</pre>
                            )}
                            {failureDetail && <ErrorDetails detail={failureDetail} />}
                          </div>
                        ) : (
                          // Assistant normal messages: render markdown
                          (msg.content || (!showReload && !showCompacting)) && (
                            <MarkdownRenderer content={content} />
                          )
                        )}
                        {showReload && (
                          <div className="flex flex-col gap-2">
                            <div className="flex items-start pt-1">
                              <TypingIndicator size={8} className="-mt-1" />
                            </div>
                            <div className="text-xs text-gray-400 italic mt-1">
                              {t(RELOAD_COPY[msg.reloading])}
                            </div>
                          </div>
                        )}
                        {showCompacting && (
                          <div className="flex flex-col gap-2">
                            <div className="flex items-start pt-1">
                              <TypingIndicator size={8} className="-mt-1" />
                            </div>
                            {showCompactingText && (
                              <div className="text-xs text-gray-400 italic mt-1">
                                {t("chat:message.compacting")}
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    )}
                  {/* What a message of the user did not give the model in
                      full (an image it cannot see, a document it could not
                      read), as its row's trace says: under its bubble. */}
                  {userNotices.length > 0 && (
                    <ul className="ml-auto flex max-w-[75%] flex-col items-end gap-0.5 px-1">
                      {userNotices.map((notice, i) => (
                        <li
                          key={`${notice.kind}-${i}`}
                          data-testid="message-notice"
                          data-kind={notice.kind}
                          className="text-xs italic text-[var(--ink-faint)]"
                        >
                          {answerNoticeText(notice) ?? t("chat:noticeUnknown")}
                        </li>
                      ))}
                    </ul>
                  )}
                  {msg.retracting && (
                    <div
                      role="status"
                      className="ml-auto flex items-center gap-1 px-1 text-xs italic text-[var(--ink-faint)]"
                    >
                      <LoaderCircle size={12} className="animate-spin" aria-hidden />
                      {t("chat:message.takingBack")}
                    </div>
                  )}
                  {isInterrupted && (
                    <div
                      data-testid="message-interrupted"
                      className="mr-auto px-1 text-xs italic text-[var(--ink-faint)]"
                    >
                      {t("chat:message.interrupted")}
                    </div>
                  )}
                  {dimmedByTakeBack && msg.id === messages.at(-1)?.id && (
                    <div
                      role="status"
                      className="flex items-center gap-1 px-1 text-xs italic text-[var(--ink-faint)]"
                    >
                      <LoaderCircle size={12} className="animate-spin" aria-hidden />
                      {t("chat:message.takingBack")}
                    </div>
                  )}
                  {waitsToRewrite && (
                    <span className="flex items-center gap-2 text-xs italic text-gray-400">
                      <LoaderCircle size={14} className="animate-spin" aria-hidden />
                      {t(pendingRewrite.edit ? "chat:edit.waiting" : "chat:regenerate.waiting")}
                      <button
                        type="button"
                        onClick={cancelPendingRewrite}
                        className="not-italic underline hover:text-white transition-colors"
                      >
                        {t(pendingRewrite.edit ? "chat:edit.cancel" : "chat:regenerate.cancel")}
                      </button>
                    </span>
                  )}
                  <div
                    className={`flex mt-1 space-x-2 opacity-0 transition-opacity duration-150 group-hover:opacity-100 group-focus-within:opacity-100 ${isEditing ? "hidden" : ""}`}
                  >
                    {/* Take back my message: only on the message whose
                        answer is being written. Never on an edit's or a
                        regenerate's message: the turn rewrites the
                        conversation from it, and Stop is its way out. */}
                    {isUser && liveHere && !turnSnapshot.live.rewrite && isLiveUserMessage(msg) && (
                      <button
                        type="button"
                        data-testid="message-take-back"
                        onClick={handleTakeBack}
                        className="flex items-center gap-1 text-xs text-gray-400 hover:text-white transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60 rounded"
                      >
                        <Pencil size={14} aria-hidden />
                        {t("chat:message.takeBack")}
                      </button>
                    )}
                    {/* Copy button */}
                    <button
                      onClick={() => {
                        // Copy the readable text the user sees, not the raw
                        // stored content with internal attachment markers.
                        navigator.clipboard.writeText(displayText).then(() => {
                          setCopiedMessageId(msg.id);
                          clearTimeout(copiedTimerRef.current);
                          copiedTimerRef.current = setTimeout(() => setCopiedMessageId(null), 1000);
                        });
                      }}
                      className="text-gray-400 hover:text-white transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60 rounded"
                      title={t("chat:message.copy")}
                    >
                      {copiedMessageId === msg.id ? (
                        <Check size={16} className="text-green-400" />
                      ) : (
                        <Copy size={16} />
                      )}
                    </button>
                    {/* Star button */}
                    <button
                      onClick={() => toggleStar(msg.id)}
                      className="text-gray-400 hover:text-white transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60 rounded"
                      title={t("chat:message.star")}
                    >
                      <Star
                        size={16}
                        className={starredIds[msg.id] ? "text-yellow-400" : ""}
                        fill={starredIds[msg.id] ? "currentColor" : "none"}
                      />
                    </button>
                    {/* Edit and Regenerate wait while a permission card
                        waits for the user's answer: shown, disabled, and
                        saying why. */}
                    {offersEdit && (
                      <button
                        type="button"
                        data-testid="message-edit"
                        onClick={() => openEditor(msg)}
                        disabled={approvalWaiting}
                        className="text-gray-400 hover:text-white focus-visible:text-white transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60 rounded disabled:opacity-40 disabled:hover:text-gray-400"
                        title={approvalWaiting ? sendBlockedByApproval : t("chat:message.edit")}
                        aria-label={t("chat:message.edit")}
                      >
                        <Pencil size={16} />
                      </button>
                    )}
                    {regenerateFrom !== null && (
                      <button
                        type="button"
                        data-testid="message-regenerate"
                        onClick={() => regenerateAnswer(regenerateFrom)}
                        disabled={approvalWaiting}
                        className="text-gray-400 hover:text-white focus-visible:text-white transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60 rounded disabled:opacity-40 disabled:hover:text-gray-400"
                        title={
                          approvalWaiting ? sendBlockedByApproval : t("chat:message.regenerate")
                        }
                        aria-label={t("chat:message.regenerate")}
                      >
                        <RotateCcw size={16} />
                      </button>
                    )}
                    {/* Delete: the last exchange, once its turn has ended. */}
                    {takeBackOffer && (
                      <button
                        type="button"
                        data-testid="message-take-back-last"
                        onClick={() => handleTakeBackLast(takeBackOffer)}
                        className="flex items-center gap-1 text-xs text-gray-400 hover:text-white focus-visible:text-white transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60 rounded"
                        title={t(
                          takeBackOffer.answered
                            ? "chat:message.takeBackLastHint"
                            : "chat:message.takeBackLastMessageHint"
                        )}
                        aria-label={t(
                          takeBackOffer.answered
                            ? "chat:message.takeBackLastHint"
                            : "chat:message.takeBackLastMessageHint"
                        )}
                      >
                        <Trash2 size={14} aria-hidden />
                        {t("chat:message.takeBackLast")}
                      </button>
                    )}
                  </div>
                  {manualRuns.length > 0 && <CompactionMarker events={manualRuns} below />}
                </div>
              );
            })}
            {contextPanels.map((panel) => (
              <ContextUsagePanel
                key={panel.key}
                usage={panel.usage}
                onDismiss={() =>
                  setContextPanels((prev) => prev.filter((p) => p.key !== panel.key))
                }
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
          </div>
        </div>
        <div className="sticky bottom-0 left-0 right-0 px-10 py-10 backdrop-blur-md flex justify-center w-full">
          <div className="relative w-full max-w-lg">
            <JumpToBottomButton visible={scrolledUp} onClick={backToBottom} />
            {/* "KB present, embedding model missing" is a state, not a turn
                error (#594): the assistant's document search cannot embed
                until the model is back on disk, so say it here, with the
                download at hand. */}
            <KbEmbeddingBanner active={Boolean(assignedModel?.is_attached_to_kb)} />
            {/* Amber memory warning, by reason, one at a time (the backend's
                precedence: a brake notice, then `gpu_contention`, then
                `bound`): the computer's memory bounds this conversation and
                even after auto-compaction the next request nearly fills that
                bound (`bound`); the computer is under memory pressure and the
                conversation will be summarized sooner (`pressure`); the
                pressure comes from other apps (`pressure_external`); or
                another app is taking the graphics card's memory and answers
                are slower (`gpu_contention`, shown from the turn's start
                when the contention is already known, polled away once it
                ends, and carrying "Free the graphics card", which unloads the
                conversation's model when the user asks, never on its own). An
                unknown reason shows nothing. Same amber vocabulary as the
                DragDropArea rejection toast. */}
            {memoryWarning && Object.hasOwn(MEMORY_WARNING_KEYS, memoryWarning.reason) && (
              <div
                role="alert"
                className="mb-3 flex flex-wrap items-center gap-2 px-3 py-2 rounded-lg bg-amber-500/15 border border-amber-500/30 text-amber-200 text-xs"
              >
                <TriangleExclamationPoint className="w-4 h-4 flex-shrink-0" />
                <span className="flex-1 min-w-0">
                  {t(MEMORY_WARNING_KEYS[memoryWarning.reason], {
                    size: formatBytes(memoryWarning.footprintBytes) ?? "?",
                  })}
                </span>
                {memoryWarning.reason === "gpu_contention" && (
                  <FreeGraphicsCardButton
                    llmId={llmId}
                    // Unloading answers 409 while the engine is busy — any
                    // conversation's turn, not just this one's (a busy engine
                    // elsewhere, the Arena's run, still answers the 409 copy).
                    disabled={engineBusy || compactingHere}
                    onFreed={cardFreed}
                  />
                )}
              </div>
            )}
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
                  onClick={retryLoad}
                  className="shrink-0 rounded-md px-2.5 py-1 font-semibold bg-white/10 hover:bg-white/15 border border-white/20 text-gray-100 transition"
                >
                  {t("common:actions.retry")}
                </button>
              </div>
            )}
            <CommandNotice notice={commandNotice} onDismiss={() => setCommandNotice(null)} />
            <CommandNotice notice={regenerateNotice} onDismiss={() => clearRegenerateNotice(id)} />
            <CommandNotice notice={editNotice} onDismiss={() => clearEditNotice(id)} />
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

      {/* An edit or a regenerate above another message of the user: what
          follows leaves. One dialog for both, naming nothing. */}
      <DropFollowingDialog
        isOpen={confirming !== null}
        onConfirm={confirmDropFollowing}
        onClose={() => setConfirming(null)}
      />

      {/* The Markdown export failed (#430). */}
      <ErrorModal errorMessage={exportError} onClose={() => setExportError("")} />

      {/* The turn failed for a reason the app can act on. */}
      <EngineFailureModal notice={engineFailure} onDismiss={() => clearEngineFailure(id)} />
    </div>
  );
}
