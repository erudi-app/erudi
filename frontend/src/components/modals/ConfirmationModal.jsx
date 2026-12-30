import React, { useEffect, useId, useRef } from "react";
import PropTypes from "prop-types";
import { Trans, useTranslation } from "react-i18next";
import { TriangleExclamationPoint } from "lucide-react";
import { formatGigabytes } from "../../i18n/format";
import DialogPanel, { BUTTON, PRIMARY, SECONDARY } from "./DialogPanel";

// What each kind of warning (`downloadWarning`, utils/modelsPage.js) looks like.
const WARNINGS = {
  tooBig: { titleKey: "models:tooBig.title", variant: "too-big", color: "text-[var(--fit-heavy)]" },
  slow: { titleKey: "models:slow.title", variant: "slow", color: "text-[var(--fit-tight)]" },
  unrated: {
    titleKey: "models:unrated.title",
    variant: "unrated",
    color: "text-[var(--fit-tight)]",
  },
};

function warningBodyKey({ kind, memoryGb, graphicsCard }) {
  if (kind === "slow") return "models:slow.body";
  if (kind === "unrated") return "models:unrated.body";
  if (!memoryGb) return "models:tooBig.memoryUnknown";
  return graphicsCard ? "models:tooBig.graphicsMemory" : "models:tooBig.memory";
}

/** What may happen with this model on this computer, and what to take instead. */
function WarningBody({ warning }) {
  const { needsGb, memoryGb, max, alternative } = warning;
  return (
    <div className="space-y-3 text-sm leading-relaxed text-gray-300/80 mb-6">
      <p>
        <Trans
          i18nKey={warningBodyKey(warning)}
          values={{ needed: formatGigabytes(needsGb), available: formatGigabytes(memoryGb), max }}
          components={{ value: <strong className="font-semibold text-[#F2F7F4]" /> }}
        />
      </p>
      <p>
        <Trans
          i18nKey={alternative ? "models:tooBig.alternative" : "models:tooBig.noAlternative"}
          values={{ name: alternative }}
          components={{ model: <span className="font-semibold text-emerald-400" /> }}
        />
      </p>
    </div>
  );
}

const warningShape = PropTypes.shape({
  kind: PropTypes.oneOf(Object.keys(WARNINGS)).isRequired,
  /** tooBig, unrated: the memory the model needs, in GB. */
  needsGb: PropTypes.number,
  /** tooBig: the total it exceeds, in GB; null when the total is not what is short. */
  memoryGb: PropTypes.number,
  /** tooBig: that memory is the graphics card's, not the computer's. */
  graphicsCard: PropTypes.bool,
  /** slow: the largest size that runs comfortably, in billions of parameters. */
  max: PropTypes.number,
  /** Name of the first recommendation for this computer, when there is one. */
  alternative: PropTypes.string,
});
WarningBody.propTypes = { warning: warningShape.isRequired };

/**
 * Asks before a download. With a `warning` (a model above what runs
 * comfortably here), says it instead: Cancel is then the highlighted button
 * and takes the focus, so Enter does not download.
 *
 * Props:
 * - text: name of the model
 * - onConfirm: () => void
 * - onCancel: () => void
 * - isOpen: boolean
 * - warning: null, or what `downloadWarning` answers, with the `alternative`
 */
export default function ConfirmationModal({ text, isOpen, onConfirm, onCancel, warning = null }) {
  const { t } = useTranslation();
  const titleId = useId();
  const cancelRef = useRef(null);
  const warns = Boolean(warning);
  const look = warning && WARNINGS[warning.kind];
  useEffect(() => {
    if (isOpen && warns) cancelRef.current?.focus();
  }, [isOpen, warns]);
  return (
    <DialogPanel
      isOpen={isOpen}
      onClose={onCancel}
      titleId={titleId}
      variant={look?.variant ?? "plain"}
    >
      <h2 id={titleId} className="text-xl font-semibold tracking-tight text-[#F2F7F4] mb-2">
        {warns && (
          <TriangleExclamationPoint
            aria-hidden
            className={`inline w-5 h-5 mr-2 align-[-3px] ${look.color}`}
          />
        )}
        <Trans
          i18nKey={look?.titleKey ?? "chat:download.confirmTitle"}
          values={{ name: text }}
          components={{
            model: <span className={`font-bold ${look?.color ?? "text-emerald-400"}`} />,
          }}
        />
      </h2>
      {warns ? (
        <WarningBody warning={warning} />
      ) : (
        <p className="text-sm text-gray-300/80 mb-6">{t("chat:download.confirmBody")}</p>
      )}

      <div className="flex flex-wrap items-center justify-end gap-3">
        <button
          ref={cancelRef}
          type="button"
          data-testid="confirmation-cancel"
          onClick={onCancel}
          className={`${BUTTON} ${warns ? PRIMARY : SECONDARY}`}
        >
          {t("common:actions.cancel")}
        </button>
        <button
          type="button"
          data-testid="confirmation-confirm"
          onClick={onConfirm}
          className={`${BUTTON} ${warns ? SECONDARY : PRIMARY}`}
        >
          {warns ? t("models:tooBig.confirm") : t("common:actions.download")}
        </button>
      </div>
    </DialogPanel>
  );
}

ConfirmationModal.propTypes = {
  text: PropTypes.string.isRequired,
  isOpen: PropTypes.bool.isRequired,
  onConfirm: PropTypes.func.isRequired,
  onCancel: PropTypes.func.isRequired,
  warning: warningShape,
};
