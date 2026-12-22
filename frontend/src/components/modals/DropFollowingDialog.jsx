import React from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import ConfirmDialog from "./ConfirmDialog";

/**
 * The confirmation an edit and a regenerate ask when another message of the
 * user follows (1.5.0): what follows leaves the conversation and the model's
 * memory. One dialog for both gestures, with fixed words — "Delete what
 * follows?", "The messages that follow will be deleted.", Confirm — that name
 * nothing: no count, no message, no star, no title. It takes no content, so
 * nothing can be named in it.
 */
export default function DropFollowingDialog({ isOpen, onConfirm, onClose }) {
  const { t } = useTranslation();
  return (
    <ConfirmDialog
      isOpen={isOpen}
      title={t("chat:dropFollowing.title")}
      message={t("chat:dropFollowing.body")}
      confirmLabel={t("chat:dropFollowing.confirm")}
      onConfirm={onConfirm}
      onClose={onClose}
      testId="drop-following"
    />
  );
}

DropFollowingDialog.propTypes = {
  isOpen: PropTypes.bool.isRequired,
  onConfirm: PropTypes.func.isRequired,
  onClose: PropTypes.func.isRequired,
};
