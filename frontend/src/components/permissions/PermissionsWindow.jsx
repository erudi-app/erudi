import React from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import ModalShell from "../modals/ModalShell";
import ConversationPermissions from "./ConversationPermissions";

/**
 * The small window the permissions command opens: this conversation's mode
 * and its own rules (`ConversationPermissions`), and the link to every rule in
 * Settings, which closes the window on its way.
 */
export default function PermissionsWindow({ isOpen, onClose, conversationId, onSettled }) {
  const { t } = useTranslation();
  return (
    <ModalShell isOpen={isOpen} onClose={onClose} title={t("permissions:window.title")}>
      {isOpen && (
        <div data-testid="permissions-window">
          <ConversationPermissions
            key={conversationId}
            conversationId={conversationId}
            onSettled={onSettled}
            onNavigate={onClose}
            variant="window"
          />
        </div>
      )}
    </ModalShell>
  );
}

PermissionsWindow.propTypes = {
  isOpen: PropTypes.bool.isRequired,
  onClose: PropTypes.func.isRequired,
  conversationId: PropTypes.oneOfType([PropTypes.string, PropTypes.number]).isRequired,
  onSettled: PropTypes.func,
};
