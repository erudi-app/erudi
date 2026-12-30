import { useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { getAttachmentNames } from "../../utils/messageContent";
import { anotherMessageFollows, messageGestures } from "../../utils/messageGestures";
import { readMessageRecord } from "../../utils/messageRecord";
import { withoutPastedImageFiles } from "../../utils/pastedImagePaths";
import {
  cancelQueuedRewrite,
  clearEditNotice,
  clearRegenerateNotice,
  edit as editTurn,
  regenerate as regenerateTurn,
  restoreToComposer,
  retract as retractTurn,
  returnQueuedItem,
  takeBackLast as takeBackLastTurn,
} from "./turnStore";

/**
 * What the messages of a thread offer (docs/guides/conversations.md): edit,
 * regenerate, delete the last exchange, take back the message being answered,
 * take a queued message back into the composer. `thread` is the
 * conversation's `useConversationThread`; `modelReady` whether its model can
 * answer, `locked` whether a compaction holds it. `onNewTurn` runs before an
 * edit or a regenerate starts (the view follows the new answer), `onNotice`
 * says what a gesture could not do.
 */
export default function useThreadGestures(
  id,
  thread,
  { modelReady, locked = false, onNewTurn, onNotice }
) {
  const { t } = useTranslation();
  const { turnSnapshot, messages, liveTurnId, idRef } = thread;
  // The answer paused on a permission card: nothing is rewritten until the
  // user answers it.
  const approvalWaiting = turnSnapshot.pendingApproval !== null;
  const errorNotice = (key) => ({ tone: "error", text: t(key) });

  // "Edit this message" (1.5.0): the message whose inline composer is open,
  // `{rowId, initial}` (`initial` its record, read back for the composer), or
  // null; and the confirmation an edit or a regenerate waits on when another
  // message follows, `{run}` (what Confirm does), or null.
  const [editing, setEditing] = useState(null);
  const [confirming, setConfirming] = useState(null);
  const [seenConversationId, setSeenConversationId] = useState(id);
  if (seenConversationId !== id) {
    setSeenConversationId(id);
    setEditing(null);
    setConfirming(null);
  }

  // What the messages offer (1.5.0, utils/messageGestures.js): "Edit this
  // message" on every message of the user, "Regenerate the answer" on every
  // answer (and on a message without one), "Delete" on the last exchange;
  // never in the summarized part. None of them while this conversation has a
  // turn live, settling, waiting or being taken back, a rewrite's old rows
  // still out of the thread, or a /compact running (`locked`): the persisted rows are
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
    locked
  );
  const gestures = useMemo(
    () => (gesturesOpen ? messageGestures(messages) : new Map()),
    [gesturesOpen, messages]
  );
  const rewritesOpen = gesturesOpen && modelReady;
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
    if (edits.length > 0) restoreToComposer(id, edits);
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

  const regenerateAnswer = (sourceRowId) => {
    const row = messages.find((m) => m.id === sourceRowId);
    if (!row || !rewritesOpen || approvalWaiting) {
      return;
    }
    confirmIfFollowed(row.id, () => {
      onNewTurn();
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
      onNewTurn();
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
    restoreToComposer(conversationId, [user, ...result.injected, ...result.queued]);
    if (result.failed && String(idRef.current) === String(conversationId)) {
      onNotice(errorNotice("chat:message.takeBackFailed"));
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
        if (here) onNotice(errorNotice(`chat:takeBackRefused.${result.refused}`));
        return;
      }
      if (!result.removed && !result.failed) return;
      // As for a live take-back: a pasted image's file went with the
      // exchange, so it comes back with no path and the composer saves it
      // again from its bytes; a picked file is never the backend's to delete.
      const user = result.removed ? withoutPastedImageFiles(content) : content;
      restoreToComposer(conversationId, [user]);
      if (result.failed && here) {
        onNotice(errorNotice("chat:message.takeBackFailed"));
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

  return {
    gestures,
    rewritesOpen,
    approvalWaiting,
    pendingRewrite,
    pendingRewriteRowId,
    cancelPendingRewrite,
    regenerateAnswer,
    editing,
    editingRowId,
    openEditor,
    submitEdit,
    closeEditor,
    confirming,
    confirmDropFollowing,
    cancelConfirm: () => setConfirming(null),
    regenerateNotice,
    editNotice,
    handleTakeBack,
    handleTakeBackLast,
    pullBackQueued,
    newestRowId,
  };
}
