import React from "react";
import PropTypes from "prop-types";
import { Laptop } from "lucide-react";
import { useTranslation } from "react-i18next";
import ProviderIcon, { PROVIDER_SHAPE } from "./ProviderIcon";

/**
 * Over the models of one place in a list of models (#901): "On this computer",
 * or a provider's name, which says when it cannot be reached.
 */
export default function ModelSectionHeading({ id, provider, unreachable = false }) {
  const { t } = useTranslation();
  return (
    <div
      id={id}
      data-testid="model-section"
      className="flex items-center gap-2 px-3 pb-1 pt-2.5 text-[11px] font-semibold uppercase tracking-[0.1em] text-gray-400"
    >
      {provider ? (
        <ProviderIcon reach={provider.reach} className="h-3.5 w-3.5" />
      ) : (
        <Laptop aria-hidden className="h-3.5 w-3.5 shrink-0" />
      )}
      <span className="truncate">{provider ? provider.name : t("chat:home.onThisComputer")}</span>
      {unreachable && (
        <span className="ml-auto shrink-0 font-normal normal-case tracking-normal text-gray-500">
          {t("chat:cloud.unreachable")}
        </span>
      )}
    </div>
  );
}

ModelSectionHeading.propTypes = {
  id: PropTypes.string,
  provider: PROVIDER_SHAPE,
  unreachable: PropTypes.bool,
};
