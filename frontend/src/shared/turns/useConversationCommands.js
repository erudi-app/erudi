import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { useTranslation } from "react-i18next";
import { API_BASE_URL } from "../../config/api.js";
import apiClient, { tracedFetch } from "../../services/api/client";
import {
  compactingVersion,
  finishCompacting,
  isCompacting,
  startCompacting,
  subscribeCompacting,
} from "../compactingConversations";
import { installedModel } from "../modelSuccessors";
import { apiErrorCodeMessage } from "../../utils/apiErrors";
import { createLogger } from "../../utils/logger";
import { waitsForAnswer } from "../../utils/slashCommands";
import {
  clearEditNotice,
  clearRegenerateNotice,
  engineVersion,
  getSnapshot,
  subscribe as subscribeTurns,
} from "./turnStore";

const log = createLogger("conversationCommands");

const COMPACT_COMMAND = { name: "compact", arg: null };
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

/**
 * What the slash commands of one conversation do (#585), and the state its
 * settings window needs: the conversation page and each panel of the Arena run
 * theirs through it. `thread` is the conversation's `useConversationThread`,
 * `settings` its `useConversationSettings`, `scrollRef` its thread's.
 * `modelsLoaded` is false until the installed `models` were read: before it, no
 * conversation is said to have lost its model. `onGone(notice)` runs when a
 * compaction finds the conversation deleted, `onExport` is /export (a page
 * whose conversations are ephemeral has none).
 *
 * Returns the conversation's model (`model`, `modelOrphaned`, `modelLocked`),
 * `compacting`, `notice` and `setNotice` (the line above the composer),
 * `contextPanels` and `dismissContextPanel`, `runCommand`, `compact` (once
 * confirmed), `startTurn` (a message is being sent: what the previous request
 * left goes), `cardFreed` (the graphics card notice unloaded the model) and
 * `popups`, the props of its `CommandPopups`.
 */
export default function useConversationCommands(
  id,
  { settings, thread, models, modelsLoaded, scrollRef, engineFailure, onGone, onExport }
) {
  const { t } = useTranslation();
  const { turnSnapshot, fetchMessages, readPendingApproval, ephemeral, reload, idRef, liveTurnId } =
    thread;
  const liveHere = turnSnapshot.live !== null;
  // +1 at each turn end, any conversation: the loaded model may have changed.
  const turnsEnded = useSyncExternalStore(subscribeTurns, engineVersion);
  // Unloads asked from the GPU contention notice: the settings window's Unload
  // button reads the loaded model again after each.
  const [cardsFreed, setCardsFreed] = useState(0);
  const cardFreed = useCallback(() => setCardsFreed((count) => count + 1), []);
  // The command being run (its popup is open), or null.
  const [openCommand, setOpenCommand] = useState(null);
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
  // The notices start over while rendering, so no render shows the previous
  // conversation's state under the new id; the usage epoch moves in the effect.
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

  // Orphaned conversation (#225): its assigned model was deleted (llm_id null)
  // or no longer exists in the installed list. Sending is blocked and the
  // header turns red until the user switches to an installed model (the
  // header's picker, the settings window's Model section and /model stay
  // usable). An assigned model whose weights are gone (an orphaned KB
  // assistant, weights_available === false) can only fail, so it blocks the
  // same way; undefined/null weights_available (remote or older backend) never
  // blocks. A model an update replaced is not missing (`installedModel`).
  const llmId = settings.values.llm_id;
  const assignedModel = installedModel(models, llmId);
  const isModelOrphaned =
    settings.loaded &&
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
  // this conversation, checked again after every wait. Resolves when all of
  // it is done.
  const compactConversation = async () => {
    const conversationId = id;
    // Its answer started since the confirmation was asked: said, not tried.
    if (getSnapshot(conversationId).live) {
      finishCompacting(conversationId);
      sayWaitForAnswer(COMPACT_COMMAND);
      return;
    }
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
        // The conversation is gone: no re-read (it would only fail).
        onGone(notice);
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
  const pickModel = (model) => thread.pickModel(model.id);

  // A permission mode change refused the card waiting here: read the
  // conversation again (its answer then holds the refusal).
  const permissionsSettled = () => {
    const conversationId = id;
    readPendingApproval(conversationId).then(() => {
      if (idRef.current === conversationId) fetchMessages();
    });
  };

  // Why /model, /context or /compact did nothing while this conversation's
  // answer is being written.
  const sayWaitForAnswer = (command) =>
    setCommandNotice({
      tone: "info",
      text: t("chat:commands.waitForAnswer", { command: command.name }),
    });

  // The model waits for this conversation's answer and for a compaction.
  const modelLocked = compactingHere || liveHere;

  // A command from the composer, its "+" menu or the header's settings icon
  // (/config). /context draws its panel and /export exports the conversation;
  // every other one opens its popup (/compact: its confirmation). A
  // conversation without a usable model is told to pick one for /compact and
  // /context, which would only fail; an ephemeral conversation is never
  // exported, and nothing is exported while /compact rewrites the history.
  const runCommand = (command) => {
    setCommandNotice(null);
    // The header greys these and the composer never offers them while this
    // conversation's turn is live; a path around both (a popup chaining into
    // another command) still lands here, so the gate holds either way.
    if (liveHere && waitsForAnswer(command)) {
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
        onExport();
      }
      return;
    }
    setOpenCommand(command);
  };

  const startTurn = () => {
    clearContextPanels();
    setCommandNotice(null);
    clearRegenerateNotice(id);
    clearEditNotice(id);
  };

  return {
    model: assignedModel,
    modelOrphaned: isModelOrphaned,
    modelLocked,
    compacting: compactingHere,
    notice: commandNotice,
    setNotice: setCommandNotice,
    contextPanels,
    dismissContextPanel: (key) => setContextPanels((prev) => prev.filter((p) => p.key !== key)),
    runCommand,
    sayWaitForAnswer,
    compact: compactConversation,
    startTurn,
    pickModel,
    cardFreed,
    popups: {
      command: openCommand,
      onClose: () => setOpenCommand(null),
      onCommand: runCommand,
      // Saving defaults reads this conversation's values: they are being
      // consumed while its answer is written, so the save waits for it.
      saveDefaultsDisabled: modelLocked,
      settings,
      model: assignedModel,
      models,
      onPickModel: pickModel,
      modelLocked,
      modelAttention: isModelOrphaned,
      // The settings window's Unload button reads the loaded model again
      // when a turn has completed anywhere (turnsEnded), when this
      // conversation's turn starts (liveHere), when the model changes and
      // when the GPU contention notice unloaded it (cardsFreed).
      unloadRefreshKey: `${turnsEnded}:${liveHere}:${llmId}:${cardsFreed}`,
      onCompact: compactConversation,
      onPermissionsSettled: permissionsSettled,
      ephemeral,
    },
  };
}
