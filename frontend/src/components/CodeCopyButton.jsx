import React, { useEffect, useRef, useState } from "react";
import PropTypes from "prop-types";
import { Check, Copy } from "lucide-react";
import { useTranslation } from "react-i18next";

const CONFIRM_MS = 1000;

// The copy button of a fenced code block. `getText` reads the block's code at
// click time (the block may still be streaming), so exactly the code is
// copied: no language label, no fences.
export default function CodeCopyButton({ getText }) {
  const { t } = useTranslation();
  const [copied, setCopied] = useState(false);
  const timerRef = useRef(null);
  useEffect(() => () => clearTimeout(timerRef.current), []);

  const copy = () => {
    // A refused clipboard write shows no confirmation: nothing was copied.
    navigator.clipboard
      ?.writeText(getText())
      .then(() => {
        setCopied(true);
        clearTimeout(timerRef.current);
        timerRef.current = setTimeout(() => setCopied(false), CONFIRM_MS);
      })
      .catch(() => {});
  };

  return (
    <>
      <button
        type="button"
        onClick={copy}
        aria-label={t("chat:message.copyCode")}
        title={copied ? t("common:actions.copied") : t("chat:message.copyCode")}
        className="absolute top-2 right-2 rounded p-1 text-gray-400 hover:text-white bg-neutral-800/80 opacity-0 group-hover/code:opacity-100 focus-visible:opacity-100 focus-visible:outline focus-visible:outline-2 focus-visible:outline-emerald-400 transition"
      >
        {copied ? <Check size={14} className="text-green-400" /> : <Copy size={14} />}
      </button>
      {/* Heard by a screen reader once the copy is done. */}
      <span aria-live="polite" className="sr-only">
        {copied ? t("common:actions.copied") : ""}
      </span>
    </>
  );
}

CodeCopyButton.propTypes = {
  getText: PropTypes.func.isRequired,
};
