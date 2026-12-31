import React, { useEffect, useId, useRef, useState } from "react";
import PropTypes from "prop-types";
import { Trans, useTranslation } from "react-i18next";
import {
  ArrowUpRight,
  BadgeCheck,
  BookOpen,
  Check,
  Info,
  LinkHorizontal,
  LoaderCircle,
  MessageSquare,
  Trash2,
  TriangleExclamationPoint,
} from "lucide-react";
import GradientBox from "./GradientBox";
import { formatGigabytes, formatPercent } from "../i18n/format";
import { BYTES_PER_GB } from "../utils/hardwareFit";
import { UPDATE_STAGE } from "../utils/modelUpdate";
import { isKbAssistant, hasMissingWeights } from "../utils/modelWeights";
import { isTestedModel } from "../utils/testedModels";
import { isVerySmallModel, SMALL_MODEL_PARAM_THRESHOLD_B } from "../utils/modelCapabilities";
import { displayModelSize } from "../utils/modelSize";
import { monthAndYear, publishedLabel } from "../utils/publishedDate";

const FOCUS_RING = "focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60";
const ACTION = `p-1.5 rounded-lg transition-colors ${FOCUS_RING}`;

/** The newer release an installed model can move to, in one sentence. */
function NewerVersion({ target }) {
  const date = monthAndYear(target.release_date);
  const size = target.artifact_size_bytes
    ? formatGigabytes(target.artifact_size_bytes / BYTES_PER_GB)
    : null;
  let key = "models:update.available";
  if (date && size) key = "models:update.availableDateSize";
  else if (date) key = "models:update.availableDate";
  else if (size) key = "models:update.availableSize";
  return (
    <p className="min-w-0 flex-1 text-xs leading-relaxed text-[var(--ink-dim)]">
      <ArrowUpRight aria-hidden className="inline w-3.5 h-3.5 mr-1.5 align-[-2px]" />
      <Trans
        i18nKey={key}
        values={{ name: target.name, date, size }}
        components={{ model: <span className="font-medium text-[var(--ink)]" /> }}
      />
    </p>
  );
}

NewerVersion.propTypes = {
  target: PropTypes.shape({
    name: PropTypes.string.isRequired,
    release_date: PropTypes.string,
    artifact_size_bytes: PropTypes.number,
  }).isRequired,
};

/** Which step the update of the row's model is at. */
function Updating({ update }) {
  const { t } = useTranslation();
  const { stage, progress, moves, oldName } = update;
  let text = t("models:update.starting");
  if (stage === UPDATE_STAGE.DOWNLOADING) {
    text = t("models:update.progress", {
      percent: formatPercent(progress, { maximumFractionDigits: 0 }),
    });
  } else if (stage === UPDATE_STAGE.MOVING) {
    text = t(moves ? "models:update.moving" : "models:update.finishing");
  } else if (stage === UPDATE_STAGE.DELETING) {
    text = t("models:update.deleting", { name: oldName });
  }
  // No live region here: the download widget already tells the steps.
  return (
    <p data-testid="installed-model-updating" className="text-xs text-emerald-300">
      <LoaderCircle
        aria-hidden
        className="inline w-3.5 h-3.5 mr-1.5 align-[-2px] motion-safe:animate-spin"
      />
      {text}
    </p>
  );
}

Updating.propTypes = {
  update: PropTypes.shape({
    stage: PropTypes.string,
    progress: PropTypes.number,
    moves: PropTypes.bool,
    oldName: PropTypes.string,
  }).isRequired,
};

/** The installed base models an orphaned assistant can run on, behind a button. */
function RebindPicker({ assistant, targets, onRebind }) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const triggerRef = useRef(null);
  const rootRef = useRef(null);
  const listId = useId();
  // Escape closes the list and gives the focus back to its trigger.
  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => {
      if (e.key === "Escape" && rootRef.current?.contains(document.activeElement)) {
        e.preventDefault();
        e.stopPropagation();
        setOpen(false);
        triggerRef.current?.focus();
      }
    };
    const onMouseDown = (e) => {
      if (!rootRef.current?.contains(e.target)) setOpen(false);
    };
    document.addEventListener("keydown", onKey);
    document.addEventListener("mousedown", onMouseDown);
    return () => {
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("mousedown", onMouseDown);
    };
  }, [open]);

  return (
    <div
      ref={rootRef}
      onBlur={(e) => {
        // Focus leaving the trigger and its list (Tab past the last entry)
        // closes the list.
        if (open && !e.currentTarget.contains(e.relatedTarget)) setOpen(false);
      }}
    >
      <button
        ref={triggerRef}
        type="button"
        aria-controls={open ? listId : undefined}
        aria-expanded={open}
        className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold bg-emerald-500/20 hover:bg-emerald-500/30 text-emerald-300 rounded-lg transition-colors ${FOCUS_RING}`}
        onClick={() => setOpen((o) => !o)}
        title={t("models:card.rebindTitle")}
      >
        <LinkHorizontal aria-hidden="true" className="w-3.5 h-3.5" />
        {t("models:card.rebind")}
      </button>
      {open && (
        // In the flow of the row, which grows with it: the list of rows
        // scrolls, so a floating menu would be cut at its edge.
        <div
          id={listId}
          className="mt-2 w-full max-w-64 bg-[#2a2a2a] border border-white/20 rounded-lg max-h-40 overflow-y-auto custom-scroll"
        >
          {targets.length === 0 ? (
            <p className="px-3 py-2 text-xs text-gray-400">{t("models:card.noRebindTarget")}</p>
          ) : (
            targets.map((target) => (
              <button
                key={target.id}
                type="button"
                className="block w-full px-3 py-2 text-left text-xs hover:bg-white/10 focus:outline-none focus-visible:bg-white/10 focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-emerald-400/60 text-gray-100 border-b border-white/10 last:border-b-0"
                onClick={() => {
                  setOpen(false);
                  onRebind(assistant, target);
                }}
              >
                {target.name}
                {target.provider && (
                  <span className="ml-1.5 text-gray-400">{target.provider.name}</span>
                )}
              </button>
            ))
          )}
        </div>
      )}
    </div>
  );
}

RebindPicker.propTypes = {
  assistant: PropTypes.object.isRequired,
  targets: PropTypes.array.isRequired,
  onRebind: PropTypes.func.isRequired,
};

/**
 * One installed model, one slim full-width row: its facts and the trash, its
 * update state (`GET /llms/local`, `update`), its actions.
 *
 * A KB assistant runs its base model's weights (its own link is a copy, it
 * owns no disk space, #208): it names that base (`baseModelName`) instead of a
 * size and a date; one on a cloud model names that model and its provider
 * (#901). When its model is gone (#225), Chat is blocked, since it can only
 * fail, and the middle column offers the models it can be re-bound to
 * (`rebindTargets`).
 *
 * A model with a newer release has the Update button (`onUpdate`), which waits,
 * and says why, while another model downloads (`downloadRunning`). While its
 * own update runs (`updating`, of the download context's `updates`), the row
 * says which step it is at instead.
 */
export default function InstalledModelRow({
  model,
  baseModelName = null,
  rebindTargets,
  updating = null,
  asking = false,
  downloadRunning = false,
  onUpdate,
  onRebind,
  onKnowledgeBase,
  onChat,
  onInfo,
  onDelete,
}) {
  const { t } = useTranslation();
  // A detail the page could not read is its word for it in the interface language.
  const isKnown = (value) => Boolean(value) && value !== t("common:status.unknown");
  const waitId = useId();
  const isAssistant = isKbAssistant(model);
  const weightsMissing = hasMissingWeights(model);
  const published = publishedLabel(model.publishedAt);
  // Every row has the same buttons: each says which model it acts on.
  const actionOn = (action) => t("models:card.actionOn", { action, name: model.name });

  let state = null;
  if (updating) {
    state = <Updating update={updating} />;
  } else if (isAssistant && weightsMissing) {
    state = <RebindPicker assistant={model} targets={rebindTargets} onRebind={onRebind} />;
  } else if (model.update?.state === "available") {
    state = (
      <div>
        <div className="flex items-center gap-4">
          <NewerVersion target={model.update.target} />
          <button
            type="button"
            data-testid="installed-model-update"
            className={`shrink-0 rounded-lg px-4 py-2 text-sm font-medium bg-[var(--fit-good)] text-[#07241d] hover:brightness-110 transition disabled:opacity-40 disabled:cursor-not-allowed ${FOCUS_RING}`}
            onClick={() => onUpdate(model)}
            disabled={downloadRunning || asking}
            aria-label={actionOn(t("models:update.action"))}
            aria-describedby={downloadRunning ? waitId : undefined}
          >
            {t("models:update.action")}
          </button>
        </div>
        {downloadRunning && (
          <p id={waitId} className="mt-1 text-[11px] leading-snug text-[var(--ink-faint)]">
            {t("models:update.waitForDownload")}
          </p>
        )}
      </div>
    );
  } else if (model.update?.state === "up_to_date") {
    state = (
      <p className="text-xs text-[var(--ink-faint)]">
        <Check aria-hidden className="inline w-3.5 h-3.5 mr-1.5 align-[-2px]" />
        {t("models:update.upToDate")}
      </p>
    );
  } else if (model.update?.state === "no_fit") {
    state = <p className="text-xs text-[var(--ink-faint)]">{t("models:update.noFit")}</p>;
  }

  // An assistant whose cloud model is gone has no folder that went missing.
  const lost = model.link === null ? "modelGone" : "weightsMissing";
  const blocked = model.link === null ? "chatBlockedModelGone" : "chatBlocked";
  const chatLabel = weightsMissing ? t(`models:card.${blocked}`) : t("common:nav.chat");
  const layout = state ? "installed-row installed-row--state" : "installed-row";

  return (
    <GradientBox
      data-testid="installed-model-row"
      data-model-id={model.id}
      className="shrink-0 bg-[#1a1a1a]/60 border border-white/10"
      contentClassName={`${layout} px-5 py-3.5`}
    >
      <div className="installed-row__facts flex items-start gap-3 min-w-0">
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-1.5 min-w-0">
            <h3 className="min-w-0 truncate text-base font-semibold text-white" title={model.name}>
              {model.name}
            </h3>
            {isTestedModel(model) && (
              <span
                className="flex items-center shrink-0 text-emerald-400"
                title={t("models:card.testedBadge")}
              >
                <BadgeCheck className="w-4 h-4" />
              </span>
            )}
          </div>
          {model.description && (
            <p className="mt-1 truncate text-xs text-[var(--ink-dim)]" title={model.description}>
              {model.description}
            </p>
          )}
          <div className="mt-1 flex flex-wrap gap-x-4 gap-y-0.5 text-xs text-gray-300">
            {weightsMissing && (
              <p className="text-red-400 font-medium">{t(`models:card.${lost}`)}</p>
            )}
            {isAssistant && !weightsMissing && (
              <p>
                {model.provider
                  ? t("models:card.runsAt", {
                      model: model.provider_model,
                      provider: model.provider.name,
                    })
                  : t("models:card.usesWeightsOf", {
                      name: baseModelName || t("models:card.itsBaseModel"),
                    })}
              </p>
            )}
            {!isAssistant && (
              <p>{t("models:card.size", { size: displayModelSize(model) ?? model.size })}</p>
            )}
            {/* Nothing at all when the publication date is unknown (#561). */}
            {!isAssistant && published && <p>{published}</p>}
            {isKnown(model.parameters) && (
              <p>{t("models:card.parameters", { parameters: model.parameters })}</p>
            )}
            {isKnown(model.lastUpdate) && (
              <p>{t("models:card.lastUpdate", { date: model.lastUpdate })}</p>
            )}
          </div>
          {/* Very small models (#381): said on the row, so a silent
              no-tool-call later does not read as a broken feature. */}
          {isVerySmallModel(model) && (
            <p
              data-testid="small-model-note"
              className="flex items-start gap-1.5 pt-1.5 text-[11px] leading-snug text-gray-400"
            >
              <TriangleExclamationPoint className="w-3.5 h-3.5 shrink-0 mt-px text-amber-500/80" />
              <span>
                {t("models:smallModelNote", { threshold: SMALL_MODEL_PARAM_THRESHOLD_B })}
              </span>
            </p>
          )}
        </div>
        <button
          type="button"
          className={`shrink-0 bg-red-500/20 hover:bg-red-500/40 ${ACTION}`}
          onClick={() => onDelete(model)}
          title={t("models:card.deleteModel")}
          aria-label={actionOn(t("models:card.deleteModel"))}
        >
          <Trash2 aria-hidden="true" className="w-4 h-4 text-red-400" />
        </button>
      </div>

      {state && (
        <div
          data-testid="installed-model-state"
          data-state={model.update?.state}
          className="installed-row__state min-w-0"
        >
          {state}
        </div>
      )}

      <div className="installed-row__actions flex items-center gap-2">
        <button
          type="button"
          className={`bg-white/10 hover:bg-white/20 ${ACTION}`}
          onClick={() => onKnowledgeBase(model)}
          title={t("common:nav.knowledgeBase")}
          aria-label={actionOn(t("common:nav.knowledgeBase"))}
        >
          <BookOpen className="w-4 h-4 text-white" />
        </button>
        <button
          type="button"
          className={`${ACTION} ${weightsMissing ? "bg-white/5 opacity-40 cursor-not-allowed" : "bg-white/10 hover:bg-white/20"}`}
          onClick={() => onChat(model)}
          disabled={weightsMissing}
          title={chatLabel}
          aria-label={actionOn(chatLabel)}
        >
          <MessageSquare className="w-4 h-4 text-white" />
        </button>
        <button
          type="button"
          className={`bg-white/10 hover:bg-white/20 ${ACTION}`}
          onClick={() => onInfo(model)}
          title={t("models:card.info")}
          aria-label={actionOn(t("models:card.info"))}
        >
          <Info className="w-4 h-4 text-white" />
        </button>
      </div>
    </GradientBox>
  );
}

InstalledModelRow.propTypes = {
  model: PropTypes.shape({
    id: PropTypes.number.isRequired,
    name: PropTypes.string.isRequired,
    size: PropTypes.string,
    description: PropTypes.string,
    publishedAt: PropTypes.string,
    parameters: PropTypes.string,
    lastUpdate: PropTypes.string,
    update: PropTypes.shape({
      state: PropTypes.oneOf(["available", "up_to_date", "no_fit", "none"]).isRequired,
      target: PropTypes.object,
    }),
  }).isRequired,
  baseModelName: PropTypes.string,
  rebindTargets: PropTypes.array.isRequired,
  updating: PropTypes.object,
  asking: PropTypes.bool,
  downloadRunning: PropTypes.bool,
  onUpdate: PropTypes.func.isRequired,
  onRebind: PropTypes.func.isRequired,
  onKnowledgeBase: PropTypes.func.isRequired,
  onChat: PropTypes.func.isRequired,
  onInfo: PropTypes.func.isRequired,
  onDelete: PropTypes.func.isRequired,
};
