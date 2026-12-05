import React from "react";
import PropTypes from "prop-types";
import { ArrowDown } from "lucide-react";
import { useTranslation } from "react-i18next";

// Shown near the composer while the user has scrolled up in the thread;
// a click goes to the latest message and the thread follows the answer again.
// Positioned against the composer's wrapper (which must be `relative`).
export default function JumpToBottomButton({ visible, onClick }) {
  const { t } = useTranslation();
  if (!visible) return null;
  return (
    <div className="pointer-events-none absolute -top-12 inset-x-0 flex justify-center">
      <button
        type="button"
        onClick={onClick}
        aria-label={t("chat:thread.backToBottom")}
        title={t("chat:thread.backToBottom")}
        className="pointer-events-auto rounded-full p-2 bg-neutral-800 border border-white/20 text-gray-200 shadow-lg hover:text-white hover:bg-neutral-700 focus-visible:outline focus-visible:outline-2 focus-visible:outline-emerald-400 transition"
      >
        <ArrowDown size={18} />
      </button>
    </div>
  );
}

JumpToBottomButton.propTypes = {
  visible: PropTypes.bool.isRequired,
  onClick: PropTypes.func.isRequired,
};
