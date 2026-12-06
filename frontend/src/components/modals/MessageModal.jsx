import React from "react";
import PropTypes from "prop-types";
import { X } from "lucide-react";
import { useTranslation } from "react-i18next";
import useCloseOnEscape from "./useCloseOnEscape";

MessageModal.propTypes = {
  isOpen: PropTypes.bool.isRequired,
  message: PropTypes.string,
  onClose: PropTypes.func.isRequired,
};

MessageModal.defaultProps = {
  message: "",
};

export default function MessageModal({
  isOpen,
  title,
  message,
  type = "info", // "success", "error", "info"
  onClose,
}) {
  const { t } = useTranslation();
  useCloseOnEscape(isOpen, onClose);
  if (!isOpen) {
    return null;
  }

  const getContentStyles = () => {
    switch (type) {
      case "success":
        return "text-green-400";
      case "error":
        return "text-red-400 bg-red-900/20 border border-red-600/30";
      default:
        return "text-white";
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      className="fixed inset-0 bg-black bg-opacity-60 backdrop-blur-sm flex items-center justify-center z-50 p-4"
    >
      <div className="bg-[#2B2B2B] rounded-2xl border border-white/10 shadow-2xl max-w-md w-full">
        {/* Header */}
        <div className="p-4 border-b border-white/10">
          <div className="flex items-center justify-between">
            <h2 className="text-xl font-bold text-white flex items-center gap-3">{title}</h2>
            <button onClick={onClose} className="text-gray-400 hover:text-white transition-colors">
              <X className="w-6 h-6" />
            </button>
          </div>
        </div>

        {/* Content */}
        <div className="p-6">
          <div className={`rounded-lg p-4 ${getContentStyles()}`}>
            <p className="text-sm">{message}</p>
          </div>
        </div>

        {/* Footer */}
        <div className="p-4 border-t border-white/10">
          <div className="flex justify-end">
            <button
              onClick={onClose}
              className="bg-gray-600 hover:bg-gray-700 text-white px-4 py-2 rounded-lg transition-colors font-medium"
            >
              {t("common:actions.close")}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
