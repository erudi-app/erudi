import React, { useId, useState } from "react";
import PropTypes from "prop-types";
import { Trans, useTranslation } from "react-i18next";
import { TriangleExclamationPoint } from "lucide-react";
import ToggleSwitch from "../ToggleSwitch";
import { formatGigabytes } from "../../i18n/format";
import { BYTES_PER_GB } from "../../utils/hardwareFit";
import { monthAndYear } from "../../utils/publishedDate";
import DialogPanel, { BUTTON, PRIMARY, SECONDARY } from "./DialogPanel";

const gigabytes = (bytes) => formatGigabytes(bytes / BYTES_PER_GB);
// What is needed rounded up, what is free rounded down, at the figure shown:
// 3.74 needed and 3.69 free never read the same.
const TENTH = BYTES_PER_GB / 10;
const atLeast = (bytes) => gigabytes(Math.ceil(bytes / TENTH) * TENTH);
const atMost = (bytes) => gigabytes(Math.floor(bytes / TENTH) * TENTH);
// Under this, a difference reads "0 GB": the two take the same room.
const SAME_SIZE_BYTES = 0.05 * BYTES_PER_GB;

/** The new model and what there is to download; what is not known is left out. */
function whatComes(t, { name, target, to_download: toDownload }, keepOld) {
  const date = monthAndYear(target.release_date);
  const dated = date ? t("models:updateDialog.dated", { name: target.name, date }) : target.name;
  if (!toDownload) return t("models:updateDialog.alreadyInstalled", { target: dated });
  const size = target.artifact_size_bytes ? gigabytes(target.artifact_size_bytes) : null;
  const key = `${keepOld ? "joins" : "replaces"}${size ? "Size" : ""}`;
  return t(`models:updateDialog.${key}`, { name, target: dated, size });
}

/** What becomes of the old model, and of the room it takes. */
function whatGoes(t, { name, target, size_difference_bytes: difference }, keepOld) {
  if (keepOld) return t("models:updateDialog.kept", { name, target: target.name });
  if (difference === null) return t("models:updateDialog.deleted", { name });
  if (Math.abs(difference) < SAME_SIZE_BYTES) return t("models:updateDialog.deletedSame", { name });
  return t(difference > 0 ? "models:updateDialog.deletedMore" : "models:updateDialog.deletedLess", {
    name,
    size: gigabytes(Math.abs(difference)),
  });
}

/**
 * Asks before an installed model is updated to its newer release, from the
 * backend's preview (`GET /llms/{id}/update`): what comes, what moves, what
 * goes. "Keep the old one too" is off at first and changes the sentences.
 * Without the room on the disk it says so, with the numbers, and offers no
 * start. Cancel has the focus.
 *
 * `changed`: the preview replaced one the user had confirmed. `starting`: the
 * start is on its way, and nothing can be clicked twice.
 */
export default function UpdateModelModal({
  preview,
  changed = false,
  starting = false,
  onConfirm,
  onCancel,
}) {
  const { t } = useTranslation();
  const titleId = useId();
  const factsId = useId();
  const [keepOld, setKeepOld] = useState(false);

  const { name, target, enough_disk: enoughDisk } = preview;
  const names = { name, target: target.name };
  const keepLabel = t("models:updateDialog.keepOld", { name });

  return (
    <DialogPanel
      isOpen
      onClose={() => {
        if (!starting) onCancel();
      }}
      titleId={titleId}
      describedBy={factsId}
      focusKey={preview}
      testId="update-dialog"
    >
      <h2 id={titleId} className="text-xl font-semibold tracking-tight text-[#F2F7F4] mb-2">
        <Trans
          i18nKey="models:updateDialog.title"
          values={{ name }}
          components={{ model: <span className="font-bold text-emerald-400" /> }}
        />
      </h2>
      {changed && (
        <p role="alert" className="mb-3 text-sm leading-relaxed text-[var(--fit-tight)]">
          {t("models:updateDialog.changed")}
        </p>
      )}
      <div
        id={factsId}
        data-testid="update-facts"
        className="space-y-3 text-sm leading-relaxed text-gray-300/80 mb-5"
      >
        <p>{whatComes(t, preview, keepOld)}</p>
        {enoughDisk && preview.conversation_count > 0 && (
          <p>
            {t("models:updateDialog.conversations", {
              ...names,
              count: preview.conversation_count,
            })}
          </p>
        )}
        {enoughDisk && preview.assistant_count > 0 && (
          <p>{t("models:updateDialog.assistants", { ...names, count: preview.assistant_count })}</p>
        )}
        {enoughDisk && <p>{whatGoes(t, preview, keepOld)}</p>}
      </div>
      {enoughDisk ? (
        <div className="mb-6 flex items-center justify-between gap-4 rounded-xl border border-white/10 bg-white/5 px-4 py-3">
          <span className="min-w-0 text-sm text-gray-100">{keepLabel}</span>
          <ToggleSwitch
            checked={keepOld}
            onChange={setKeepOld}
            label={keepLabel}
            disabled={starting}
          />
        </div>
      ) : (
        <p role="alert" className="mb-6 text-sm leading-relaxed text-[#F2F7F4]">
          <TriangleExclamationPoint
            aria-hidden
            className="inline w-4 h-4 mr-1.5 align-[-3px] text-[var(--fit-heavy)]"
          />
          {t("models:updateDialog.noRoom", {
            required: atLeast(preview.disk_required_bytes),
            free: atMost(preview.disk_free_bytes),
          })}
        </p>
      )}
      <div className="flex flex-wrap items-center justify-end gap-3">
        <button
          data-initial-focus=""
          type="button"
          data-testid="update-cancel"
          onClick={onCancel}
          disabled={starting}
          className={`${BUTTON} ${SECONDARY} disabled:opacity-50`}
        >
          {enoughDisk ? t("common:actions.cancel") : t("common:actions.close")}
        </button>
        {enoughDisk && (
          <button
            type="button"
            data-testid="update-confirm"
            onClick={() => onConfirm(keepOld)}
            disabled={starting}
            className={`${BUTTON} ${PRIMARY} disabled:opacity-50`}
          >
            {t("models:updateDialog.start")}
          </button>
        )}
      </div>
    </DialogPanel>
  );
}

UpdateModelModal.propTypes = {
  /** `ModelUpdatePreview` (backend/src/domains/llms/schemas.py). */
  preview: PropTypes.shape({
    name: PropTypes.string.isRequired,
    target: PropTypes.shape({
      name: PropTypes.string.isRequired,
      release_date: PropTypes.string,
      artifact_size_bytes: PropTypes.number,
    }).isRequired,
    to_download: PropTypes.bool.isRequired,
    size_difference_bytes: PropTypes.number,
    conversation_count: PropTypes.number.isRequired,
    assistant_count: PropTypes.number.isRequired,
    disk_free_bytes: PropTypes.number,
    disk_required_bytes: PropTypes.number,
    enough_disk: PropTypes.bool.isRequired,
  }).isRequired,
  changed: PropTypes.bool,
  starting: PropTypes.bool,
  onConfirm: PropTypes.func.isRequired,
  onCancel: PropTypes.func.isRequired,
};
