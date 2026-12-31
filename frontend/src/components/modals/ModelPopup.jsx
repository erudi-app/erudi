import React, { useEffect } from "react";
import PropTypes from "prop-types";
import { Check } from "lucide-react";
import { useTranslation } from "react-i18next";
import ModalShell from "./ModalShell";
import { Field } from "./ConfigPopup";
import { offeredModels } from "../../utils/modelWeights";
import { checkProviders, modelSections, useUnreachableProviders } from "../../utils/cloudModels";
import ModelSectionHeading from "../ModelSectionHeading";

/**
 * /model (#585): the models a conversation can run on, the installed ones then
 * each cloud provider's (#901), greyed when it cannot be reached. A model
 * whose weights are missing (an orphaned knowledge-base assistant, #376) is
 * not offered. Picking the current model only closes the popup. In the Arena's
 * composer (`everyPanel`) the pick is every panel's.
 */
export default function ModelPopup({
  isOpen,
  onClose,
  models,
  currentId,
  onPick,
  everyPanel = false,
}) {
  const { t } = useTranslation();
  const unreachable = useUnreachableProviders();
  const sections = modelSections(offeredModels(models));
  const titled = sections.some(({ provider }) => provider);
  useEffect(() => {
    if (isOpen && titled) checkProviders();
  }, [isOpen, titled]);
  const label = t("chat:modelPopup.listLabel");

  const pick = (model) => {
    if (model.id !== currentId) onPick(model);
    onClose();
  };

  return (
    <ModalShell
      isOpen={isOpen}
      onClose={onClose}
      title={t("chat:modelPopup.title")}
      subtitle={t(everyPanel ? "arena:everyPanel.model" : "chat:modelPopup.subtitle")}
    >
      <Field label={label} help={t("chat:modelPopup.help")}>
        {sections.length === 0 ? (
          <p className="text-sm text-gray-400">{t("chat:modelPopup.empty")}</p>
        ) : (
          <div role="group" aria-label={label} className="max-h-80 overflow-y-auto custom-scroll">
            {sections.map(({ provider, models: listed }) => (
              <section key={provider?.id ?? 0}>
                {titled && (
                  <ModelSectionHeading
                    provider={provider}
                    unreachable={Boolean(unreachable[provider?.id])}
                  />
                )}
                <ul className="flex flex-col gap-1.5">
                  {listed.map((model) => (
                    <li key={model.id}>
                      <ModelButton
                        model={model}
                        current={model.id === currentId}
                        disabled={Boolean(unreachable[provider?.id])}
                        onClick={() => pick(model)}
                      />
                    </li>
                  ))}
                </ul>
              </section>
            ))}
          </div>
        )}
      </Field>
    </ModalShell>
  );
}

function ModelButton({ model, current, disabled, onClick }) {
  const { t } = useTranslation();
  return (
    <button
      type="button"
      aria-current={current ? "true" : undefined}
      disabled={disabled}
      onClick={onClick}
      className={[
        "w-full flex items-center justify-between gap-3 rounded-xl px-4 py-2.5 text-left text-sm",
        "border transition disabled:cursor-default disabled:text-gray-500",
        current
          ? "border-emerald-400/40 bg-emerald-500/10 text-emerald-100"
          : "border-white/10 bg-white/5 enabled:hover:bg-white/10 text-gray-100",
      ].join(" ")}
    >
      <span className="truncate" title={model.name}>
        {model.name}
      </span>
      {current && (
        <span className="inline-flex shrink-0 items-center gap-1 text-xs text-emerald-300">
          <Check className="w-3.5 h-3.5" aria-hidden />
          {t("chat:modelPopup.current")}
        </span>
      )}
    </button>
  );
}

ModelButton.propTypes = {
  model: PropTypes.shape({ name: PropTypes.string.isRequired }).isRequired,
  current: PropTypes.bool.isRequired,
  disabled: PropTypes.bool.isRequired,
  onClick: PropTypes.func.isRequired,
};

ModelPopup.propTypes = {
  isOpen: PropTypes.bool.isRequired,
  onClose: PropTypes.func.isRequired,
  models: PropTypes.arrayOf(
    PropTypes.shape({
      id: PropTypes.oneOfType([PropTypes.string, PropTypes.number]).isRequired,
      name: PropTypes.string.isRequired,
    })
  ).isRequired,
  currentId: PropTypes.oneOfType([PropTypes.string, PropTypes.number]),
  onPick: PropTypes.func.isRequired,
  everyPanel: PropTypes.bool,
};
