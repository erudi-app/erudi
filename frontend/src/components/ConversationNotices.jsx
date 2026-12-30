import React from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import CommandNotice from "./CommandNotice";
import MemoryWarning from "./MemoryWarning";
import RetryNotice from "./RetryNotice";
import { clearEditNotice, clearRegenerateNotice } from "../shared/turns/turnStore";

/**
 * What a conversation says under its thread: the memory warning, that it no
 * longer exists or could not be read, and the outcome of a command, a
 * regenerate or an edit. The conversation page shows it above its composer,
 * each panel of the Arena at its foot. `thread`, `commands` and `actions` are the
 * conversation's hooks (`useConversationThread`, `useConversationCommands`,
 * `useThreadGestures`), `llmId` its model.
 */
export default function ConversationNotices({ id, thread, commands, actions, llmId }) {
  const { t } = useTranslation();
  const { turnSnapshot, conversationGone, loadFailed, reload } = thread;
  return (
    <>
      <MemoryWarning
        id={id}
        warning={turnSnapshot.memoryWarning}
        llmId={llmId}
        disabled={commands.compacting}
        onFreed={commands.cardFreed}
      />
      {conversationGone && (
        <div
          role="status"
          data-testid="conversation-gone"
          className="mb-3 px-3 py-2 rounded-lg bg-white/5 border border-white/10 text-gray-300 text-xs"
        >
          {t("chat:conversation.gone")}
        </div>
      )}
      {loadFailed && <RetryNotice onRetry={reload} />}
      <CommandNotice notice={commands.notice} onDismiss={() => commands.setNotice(null)} />
      <CommandNotice
        notice={actions.regenerateNotice}
        onDismiss={() => clearRegenerateNotice(id)}
      />
      <CommandNotice notice={actions.editNotice} onDismiss={() => clearEditNotice(id)} />
    </>
  );
}

ConversationNotices.propTypes = {
  id: PropTypes.string.isRequired,
  thread: PropTypes.object.isRequired,
  commands: PropTypes.object.isRequired,
  actions: PropTypes.object.isRequired,
  llmId: PropTypes.number,
};
