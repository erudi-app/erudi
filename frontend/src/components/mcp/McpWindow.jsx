import React from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import ModalShell from "../modals/ModalShell";
import { CONVERSATIONS_SHAPE } from "../permissions/ConversationPermissions";
import ConversationMcp from "./ConversationMcp";

/**
 * The small window the mcp command opens (#543): the servers, how each stands,
 * and its switch for this conversation, or for every panel of the Arena.
 */
export default function McpWindow({ isOpen, onClose, conversations }) {
  const { t } = useTranslation();
  return (
    <ModalShell isOpen={isOpen} onClose={onClose} title={t("mcp:window.title")}>
      {isOpen && (
        <div data-testid="mcp-window">
          <ConversationMcp variant="window" conversations={conversations} onNavigate={onClose} />
        </div>
      )}
    </ModalShell>
  );
}

McpWindow.propTypes = {
  isOpen: PropTypes.bool.isRequired,
  onClose: PropTypes.func.isRequired,
  conversations: CONVERSATIONS_SHAPE.isRequired,
};
