import React from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import { inferenceTierKey } from "../utils/inferenceTier";
import { formatNumber } from "../i18n/format";

/**
 * The panel's thesis: a compact instrument readout of the user's machine, from the
 * startup benchmark. It states the silicon, the memory budget, and the recommended
 * model-size window every card downstream is judged against. Monospace numbers, no
 * icons — the figures themselves carry it, like a spec sheet.
 */
function Stat({ value, unit, label }) {
  if (value === null || value === undefined) {
    return null;
  }
  return (
    <div className="leading-tight">
      <div className="mono text-[var(--ink)] text-[15px]">
        {typeof value === "number" ? formatNumber(value) : value}
        {unit && <span className="text-[var(--ink-dim)] text-xs ml-0.5">{unit}</span>}
      </div>
      <div className="eyebrow !text-[10px] !tracking-[0.14em] mt-0.5">{label}</div>
    </div>
  );
}

Stat.propTypes = {
  value: PropTypes.oneOfType([PropTypes.string, PropTypes.number]),
  unit: PropTypes.string,
  label: PropTypes.string,
};

// The backend's inference tiers (global_inference_label) each have a translated
// name (utils/inferenceTier, shared with the Knowledge Base page, #387). An
// unknown label is shown as the backend sent it.

export default function MachineReadout({ machine, loading }) {
  const { t } = useTranslation();

  if (loading) {
    return (
      <div
        data-testid="machine-readout"
        data-loading="true"
        className="rounded-2xl border border-[var(--line)] bg-[var(--surface)] h-[86px] flex items-center justify-center"
      >
        <div className="text-[var(--ink-faint)] mono text-xs">
          {t("models:machine.readingHardware")}
        </div>
      </div>
    );
  }

  const m = machine || {};
  const range = m.range || {};
  const hasRange = typeof range.min === "number" && typeof range.max === "number";
  const tier = inferenceTierKey(m.inferenceLabel);
  const tierLabel = tier ? t(`models:machine.tier.${tier}`) : m.inferenceLabel;
  const notAvailable = t("models:machine.notAvailable");

  // Apple Silicon shares one pool between CPU and GPU ("Unified memory"); CPU and
  // CUDA machines expose it as plain system "RAM", and CUDA adds a separate VRAM
  // stat from vram_total_gb (#202).
  const isCuda = m.backend === "CUDA";
  const memoryLabel =
    m.backend === "MLX" ? t("models:machine.unifiedMemory") : t("models:machine.ram");
  const gbUnit = t("common:units.gb");

  return (
    <div
      data-testid="machine-readout"
      data-loading="false"
      className="relative overflow-hidden rounded-2xl border border-[var(--line)] bg-[var(--surface)] rise"
    >
      {/* faint corner glow toward the recommendation — the one thing to look at */}
      <div
        className="pointer-events-none absolute -right-24 -top-24 w-72 h-72 rounded-full blur-3xl"
        style={{ background: "radial-gradient(circle, rgba(52,214,165,0.10), transparent 70%)" }}
      />
      <div className="relative flex flex-wrap items-center gap-x-8 gap-y-4 px-6 py-5">
        <div className="pr-8 lg:border-r border-white/10">
          <div className="eyebrow mb-1.5">{t("models:machine.yourMachine")}</div>
          <div className="flex flex-wrap items-baseline gap-x-2.5">
            <span className="text-xl font-semibold text-[var(--ink)] tracking-tight leading-none">
              {m.chip || t("common:status.unknown")}
            </span>
            <span className="text-[12px] text-[var(--ink-dim)]">
              {t("models:machine.runtime", { backend: m.backend || "" })}
            </span>
          </div>
        </div>

        <div className="flex flex-1 flex-wrap items-center gap-x-7 gap-y-4">
          <Stat value={m.memoryGb} unit={gbUnit} label={memoryLabel} />
          {isCuda && <Stat value={m.vramGb} unit={gbUnit} label={t("models:machine.vram")} />}
          <Stat value={m.gpuCores} label={t("models:machine.gpuCores")} />
          <Stat
            value={m.bandwidth}
            unit={t("models:machine.bandwidthUnit")}
            label={t("models:machine.bandwidth")}
          />
          <Stat value={tierLabel || notAvailable} label={t("models:machine.inference")} />
        </div>

        <div className="flex items-end gap-4 lg:border-l border-white/10 lg:pl-8">
          <div>
            <div className="eyebrow mb-1">{t("models:machine.sweetSpot")}</div>
            <div className="flex items-baseline gap-1">
              <span
                className="mono text-2xl font-semibold leading-none"
                style={{ color: "var(--fit-good)" }}
              >
                {hasRange
                  ? t("models:machine.rangeValue", { min: range.min, max: range.max })
                  : notAvailable}
              </span>
              <span className="mono text-sm" style={{ color: "var(--fit-good)" }}>
                {t("models:machine.paramUnit")}
              </span>
            </div>
          </div>
          <div className="max-w-[170px] text-[11px] leading-snug text-[var(--ink-dim)]">
            {hasRange
              ? t("models:machine.comfortable", { max: range.max })
              : t("models:machine.gaugeHint")}
          </div>
        </div>
      </div>
    </div>
  );
}

MachineReadout.propTypes = {
  machine: PropTypes.object,
  loading: PropTypes.bool,
};
