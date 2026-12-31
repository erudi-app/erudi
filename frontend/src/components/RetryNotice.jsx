import React from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";

/** Something that could not be read (a conversation unless `message` says what), and its Retry. */
export default function RetryNotice({ onRetry, message = null }) {
  const { t } = useTranslation();
  return (
    <div
      role="alert"
      className="mb-3 flex items-center justify-between gap-3 px-3 py-2 rounded-lg bg-red-500/10 border border-red-500/30 text-red-200 text-xs"
    >
      <span>{message ?? t("chat:conversation.loadFailed")}</span>
      <button
        type="button"
        onClick={onRetry}
        className="shrink-0 rounded-md px-2.5 py-1 font-semibold bg-white/10 hover:bg-white/15 border border-white/20 text-gray-100 transition"
      >
        {t("common:actions.retry")}
      </button>
    </div>
  );
}

RetryNotice.propTypes = {
  onRetry: PropTypes.func.isRequired,
  message: PropTypes.string,
};
