import React from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import ModalShell from "../modals/ModalShell";
import ConversationPermissions, {
  CONVERSATIONS_SHAPE,
  isEveryPanel,
} from "./ConversationPermissions";

/**
 * The small window the permissions command opens: this conversation's mode
 * and its own rules (`ConversationPermissions`, of every panel in the Arena's
 * composer), and the link to every rule in
 * Settings, which closes the window on its way.
 */
export default function PermissionsWindow({
  isOpen,
  onClose,
  conversations,
  onSettled,
  onModePicked,
}) {
  const { t } = useTranslation();
  return (
    <ModalShell
      isOpen={isOpen}
      onClose={onClose}
      title={t(
        isEveryPanel(conversations) ? "arena:everyPanel.permissions" : "permissions:window.title"
      )}
    >
      {isOpen && (
        <div data-testid="permissions-window">
          <ConversationPermissions
            conversations={conversations}
            onSettled={onSettled}
            onModePicked={onModePicked}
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
  conversations: CONVERSATIONS_SHAPE.isRequired,
  onSettled: PropTypes.func,
  onModePicked: PropTypes.func,
};
