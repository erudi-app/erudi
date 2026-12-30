import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { API_BASE_URL } from "../../config/api.js";
import apiClient, { tracedFetch } from "../../services/api/client";
import { useConversationList } from "../conversationList";
import { useDownloadModal } from "../../contexts/DownloadModalContext";
import { useBackendReadyCount } from "../hooks/useBackendReadyCount";
import useConversationFolder from "../hooks/useConversationFolder";
import { responseError } from "../../utils/apiErrors";
import { markEphemeral } from "../../utils/ephemeralConversations";
import { createLogger } from "../../utils/logger";
import { getImagePaths } from "../../utils/messageContent";
import { IMAGE_REFUSAL_KEYS } from "../../utils/imageRefusals";
import { keptFromSeparator } from "../../utils/messageGestures";
import {
  acknowledgeSettled,
  answerApproval,
  approvalReadMark,
  coverRegenerate,
  getSnapshot,
  reconcileQueue,
  registerFlusher,
  setPendingApproval,
} from "./turnStore";
import {
  isNewRow,
  resumedRowIdOf,
  rowMatches,
  settledCoveredBy,
  turnTail,
  withoutReplacedRows,
  withoutResumedRow,
} from "./threadRows";
import useConversationTurn from "./useConversationTurn";

const log = createLogger("conversationThread");

// Waits between re-reads of the rows while a settled turn's assistant row is
// not written yet (0.3, 1, 3, 7, 15 s after the stop, then every 10 s), until
// about two minutes. The backend writes the interrupted answer within a few
// hundred milliseconds of the stop, so the first read lands close behind it.
const SETTLED_POLL_DELAYS_MS = [300, 700, 2000, 4000, 8000, 10000];
const SETTLED_POLL_GIVE_UP_MS = 120000;

/**
 * One conversation's thread, as a page shows it: the rows read from the
 * backend, followed by the turn store's tail (the turn being answered, the
 * settled one until a read covers it, the queued messages). The conversation
 * page and each panel of the Arena show theirs through it.
 *
 * `settings` is the conversation's `useConversationSettings`: the row read
 * here is handed to its `adopt`, and its `flush` runs before each turn. The row
 * is read again when the installed models change: a model update moves its
 * conversations by itself.
 *
 * Returns `turnSnapshot` (the store's), `messages` (the rows), what to draw
 * (`displayedMessages`, `movedSeparator`), the stars, `loadFailed` and
 * `conversationGone`, the folder the user chose for it (`folder`, null for its
 * own work folder, and `folderMissing`), `reload()` (reads the conversation again) and
 * `fetchMessages()` (its rows only), and the gestures that need nothing but
 * the thread: `pickModel`, `decideApproval`, `toggleStar`, `openWorkFolder`.
 */
export default function useConversationThread(id, { adopt, loadStamp, flush, changeModel }) {
  // This conversation's turn, owned by the session store: it keeps running
  // when nothing shows it, and this hook reattaches to it by subscribing.
  // `messages` holds the fetched DB rows only; the snapshot's tail is appended
  // at render.
  const turnSnapshot = useConversationTurn(id);
  const [messages, setMessages] = useState([]);
  const [starredIds, setStarredIds] = useState({});
  // Which conversation the current `messages` state belongs to. Session-only
  // image bytes are preserved from `prev` on a refetch, but ONLY when prev is
  // the same conversation — otherwise a previously-viewed chat's images bleed
  // onto a different chat by matching index/content.
  const loadedConvIdRef = useRef(null);
  // The conversation could not be read: an error with a Retry, which runs
  // the load again (`loadAttempt`); the composer stays locked meanwhile.
  const [loadFailed, setLoadFailed] = useState(false);
  // The conversation no longer exists (its detail answered 404: an ephemeral
  // one deleted when it was left, a delete from another window): said, with
  // no Retry, and no error record, since it is what the user's own action
  // did. The composer stays locked.
  const [conversationGone, setConversationGone] = useState(false);
  const [loadAttempt, setLoadAttempt] = useState(0);
  // An ephemeral conversation (#428): badged, never exported, never titled.
  const [ephemeral, setEphemeral] = useState(false);
  // The folder the conversation works in (#541), and whether it is there.
  const [folder, setFolder] = useState(null);
  const { missing: folderMissing, check: checkFolder } = useConversationFolder(id, folder);
  // A backend restarted under this page (the inference-engine switch) was
  // gone for a while: what the page read meanwhile failed, and the answer it
  // cut was saved by the backend as it stopped (#817). Each time the new
  // backend is ready, the conversation is read again.
  const backendReadyCount = useBackendReadyCount();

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

  // The page-local notices start over while rendering, so no render shows the
  // previous conversation's state under the new id.
  const [seenConversationId, setSeenConversationId] = useState(id);
  if (seenConversationId !== id) {
    setSeenConversationId(id);
    setLoadFailed(false);
    setConversationGone(false);
    setEphemeral(false);
    setFolder(null);
  }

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

  // The installed models changed (a download completed, a step of a model
  // update, #560): an update moves this conversation to the new model, with the
  // settings that follow it, and refuses the card that waits under the old one.
  const { completionCount } = useDownloadModal();
  const completionSeenRef = useRef(completionCount);
  useEffect(() => {
    if (completionSeenRef.current === completionCount) return undefined;
    completionSeenRef.current = completionCount;
    let cancelled = false;
    const readModelAgain = async () => {
      const stamp = loadStamp();
      try {
        const conversation = await apiClient.get(`/conversations/${id}`);
        if (cancelled) return;
        // A setting saved meanwhile is newer than this row: read it again.
        if (!adopt(conversation, stamp)) {
          await readModelAgain();
          return;
        }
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
    fetchMessages();
  }, [id, turnSnapshot.endedSeq, fetchMessages]);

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

  // The turn being answered, and its message: the store's bubble, or the
  // persisted row that already covers it.
  const liveTurnId = turnSnapshot.live?.turnId ?? null;
  const liveUserMessageId = turnSnapshot.live?.userMessageId ?? null;
  const isLiveUserMessage = (msg) =>
    liveTurnId !== null &&
    (msg.id === `turn-${liveTurnId}-user` ||
      (liveUserMessageId !== null && msg.id === liveUserMessageId));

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

  // Reads the conversation again, its row and its messages.
  const reload = useCallback(() => {
    setLoadFailed(false);
    setLoadAttempt((n) => n + 1);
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

  // The card's four answers: a turn of the conversation (the store's), which
  // continues the paused answer whose trace holds the card.
  const decideApproval = (msg, approvalId, answer, reason) => {
    if (!answerApproval(id, { approvalId, answer, reason, priorTrace: msg.trace ?? [] })) {
      // Not the card waiting (answered elsewhere meanwhile): read it again.
      fetchMessages();
    }
  };

  // Another model answers from now on (resolves false when the switch could
  // not be saved). A card waiting here is refused by the backend when the model
  // changes: the conversation is read again once the switch is saved.
  const pickModel = async (modelId) => {
    const hadCard = Boolean(turnSnapshot.pendingApproval);
    const switched = await changeModel(modelId);
    if (hadCard && switched) {
      await readPendingApproval(id);
      if (idRef.current === id) fetchMessages();
    }
    return switched;
  };

  return {
    turnSnapshot,
    messages,
    displayedMessages,
    movedSeparator,
    starredIds,
    toggleStar,
    fetchMessages,
    readPendingApproval,
    loadFailed,
    conversationGone,
    ephemeral,
    folder,
    folderMissing,
    reload,
    idRef,
    liveTurnId,
    isLiveUserMessage,
    pickModel,
    decideApproval,
    openWorkFolder,
  };
}
