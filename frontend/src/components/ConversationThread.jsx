import React, { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import {
  Check,
  Copy,
  FileText,
  LoaderCircle,
  Pencil,
  RotateCcw,
  Star,
  Trash2,
  Unplug,
} from "lucide-react";
import CompactionMarker from "./CompactionMarker";
import ErrorDetails from "./ErrorDetails";
import InlineMessageEditor from "./InlineMessageEditor";
import MarkdownRenderer from "./MarkdownRenderer";
import QueuedMessage from "./QueuedMessage";
import TraceStrip from "./TraceStrip";
import TypingIndicator from "./TypingIndicator";
import PermissionEvents from "./permissions/PermissionEvents";
import DropFollowingDialog from "./modals/DropFollowingDialog";
import {
  ERROR_SENTINEL,
  getAttachmentNames,
  getDisplayContent,
  isGenericFailure,
} from "../utils/messageContent";
import { IMAGE_REFUSAL_KEYS } from "../utils/imageRefusals";
import { withCuratedTurn } from "../utils/curatedTurns";
import { answerNoticeText, withNotices } from "../utils/answerNotices";
import { splitInterruptedAnswer } from "../utils/interruptedAnswer";
import {
  answerNoticesOf,
  automaticCompactions,
  curatedErrorOf,
  errorDetailOf,
  hasStripEvents,
  manualCompactions,
  permissionItemsOf,
  serversMissedBy,
} from "../utils/traceEvents";
import { isWaitingForApproval, withoutApprovalMarker } from "../utils/permissions";

// Presentation-only tokens kept out of the JSX tree (they are class names and
// CSS, not copy).
const HIDE_SCROLLBAR_CSS = "::-webkit-scrollbar { display: none; }";
// The reload state's copy, by the `reason` of the `memory_reload` event.
const RELOAD_COPY = {
  memory: "chat:message.memoryReload",
  idle: "chat:message.idleReload",
  manual: "chat:message.manualReload",
};
const alignmentClassFor = (isUser) => (isUser ? "items-end" : "items-start");
const bubbleClassFor = (isUser, isError, userBubbleClass) => {
  if (isUser) {
    return `${userBubbleClass} ml-auto rounded-tr-none text-white`;
  }
  return isError ? "text-red-400 mr-auto rounded-tl-none" : " text-white mr-auto rounded-tl-none";
};
// An answer with nothing to show but its permission events: paused on a card
// with no notice before its stored line (never shown), or settled before a
// refetch with no text.
const answerIsOnlyPermissions = (msg) =>
  (isWaitingForApproval(msg.content) && !withoutApprovalMarker(msg.content).trim()) ||
  (!msg.content && !msg.streaming && permissionItemsOf(msg.trace).length > 0);
/**
 * The messages of a conversation, with what each offers: the one drawing of a
 * thread, on the conversation page and in each panel of the Arena. `thread`
 * is its `useConversationThread`, `actions` its `useThreadGestures`,
 * `scrollRef` its `useFollowBottom`'s. `onTakeBack(turnId)` takes back the
 * message being answered and `onPullBack(turnId)` brings a queued one back into
 * the composer, except those `keptTurns` names (their turn ids, separated by
 * spaces). `children` follow the messages.
 */
export default function ConversationThread({
  thread,
  actions,
  scrollRef,
  onTakeBack,
  onPullBack,
  keptTurns = "",
  userBubbleClass = "bg-[#191919]",
  className = "px-10 pt-10 pb-4",
  children = null,
}) {
  const { t } = useTranslation();
  const {
    turnSnapshot,
    messages,
    displayedMessages,
    movedSeparator,
    starredIds,
    toggleStar,
    liveTurnId,
    isLiveUserMessage,
    decideApproval,
    openWorkFolder,
  } = thread;
  const {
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
    cancelConfirm,
    handleTakeBackLast,
  } = actions;
  const kept = keptTurns.split(" ");
  const liveHere = turnSnapshot.live !== null;
  // The first exchange's answer takes longer (the model loads cold): the
  // store derives it and clears it at the first stream event.
  const firstReplyPending = turnSnapshot.live?.firstReply ?? false;
  const sendBlockedByApproval = t("chat:composer.sendBlockedByApproval");
  const [copiedMessageId, setCopiedMessageId] = useState(null);
  // The pending reset of the "copied" tick. Held in a ref so a second copy
  // restarts it and leaving the page cancels it.
  const copiedTimerRef = useRef(null);
  useEffect(() => () => clearTimeout(copiedTimerRef.current), []);

  return (
    <>
      <div
        ref={scrollRef}
        className={`flex-1 overflow-y-auto ${className}`}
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
            const bubbleClass = bubbleClassFor(isUser, isError, userBubbleClass);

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
                  onPullBack={
                    kept.includes(msg.queuedTurnId) ? null : () => onPullBack(msg.queuedTurnId)
                  }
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
                  <TraceStrip events={traceEvents} live={traceLive} onOpenFolder={openWorkFolder} />
                )}
                {!isUser &&
                  serversMissedBy(msg.trace).map((server) => (
                    <p
                      key={server}
                      data-testid="mcp-unavailable"
                      className="mb-1 flex items-center gap-1.5 text-xs text-[var(--ink-faint)]"
                    >
                      <Unplug className="h-3.5 w-3.5 shrink-0" aria-hidden />
                      {t("mcp:trace.unavailable", { server })}
                    </p>
                  ))}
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
                              return Array.from({ length: Math.max(0, fallbackCount) }, (_, i) => (
                                <span
                                  key={i}
                                  className="inline-flex items-center gap-1 text-xs text-[var(--ink-faint)] border border-[var(--line)] rounded px-2 py-0.5 w-fit"
                                >
                                  {t("chat:message.imagePlaceholder")}
                                </span>
                              ));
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
                  {isUser &&
                    liveHere &&
                    !turnSnapshot.live.rewrite &&
                    !kept.includes(liveTurnId) &&
                    isLiveUserMessage(msg) && (
                      <button
                        type="button"
                        data-testid="message-take-back"
                        onClick={() => onTakeBack(liveTurnId)}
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
                      title={approvalWaiting ? sendBlockedByApproval : t("chat:message.regenerate")}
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
          {children}
        </div>
      </div>
      {/* An edit or a regenerate above another message of the user: what
          follows leaves. One dialog for both, naming nothing; over the whole
          window, not inside an Arena panel. */}
      {createPortal(
        <DropFollowingDialog
          isOpen={confirming !== null}
          onConfirm={confirmDropFollowing}
          onClose={cancelConfirm}
        />,
        document.body
      )}
    </>
  );
}

ConversationThread.propTypes = {
  thread: PropTypes.object.isRequired,
  actions: PropTypes.object.isRequired,
  scrollRef: PropTypes.object.isRequired,
  onTakeBack: PropTypes.func.isRequired,
  onPullBack: PropTypes.func.isRequired,
  keptTurns: PropTypes.string,
  userBubbleClass: PropTypes.string,
  className: PropTypes.string,
  children: PropTypes.node,
};
