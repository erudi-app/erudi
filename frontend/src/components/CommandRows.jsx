import React from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import ContextUsagePanel from "./ContextUsagePanel";
import TypingIndicator from "./TypingIndicator";

/**
 * What the commands of a conversation draw at the end of its thread: a panel
 * per context usage read, and the line shown while a compaction runs.
 * `commands` is its `useConversationCommands`.
 */
export default function CommandRows({ commands }) {
  const { t } = useTranslation();
  return (
    <>
      {commands.contextPanels.map((panel) => (
        <ContextUsagePanel
          key={panel.key}
          usage={panel.usage}
          onDismiss={() => commands.dismissContextPanel(panel.key)}
        />
      ))}
      {commands.compacting && (
        <div
          role="status"
          className="flex items-center justify-center gap-2 text-xs italic text-gray-400"
        >
          <TypingIndicator size={6} />
          <span>{t("chat:message.compacting")}</span>
        </div>
      )}
    </>
  );
}

CommandRows.propTypes = {
  commands: PropTypes.object.isRequired,
};
