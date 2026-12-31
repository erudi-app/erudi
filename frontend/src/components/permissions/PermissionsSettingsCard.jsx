import React, { forwardRef, useEffect, useState } from "react";
import PropTypes from "prop-types";
import { ShieldCheck } from "lucide-react";
import { useTranslation } from "react-i18next";
import SettingsCard from "../SettingsCard";
import SegmentedControl from "../SegmentedControl";
import apiClient from "../../services/api/client";
import {
  PERMISSION_MODES,
  decisionsFor,
  groupLabel,
  groupRules,
  ruleWords,
} from "../../utils/permissions";

// The tone of each rule decision in its segmented control.
export const DECISION_TONES = { allow: "good", ask: "ask", refuse: "neutral" };

/** The three mode cards: one pressed, Never ask in the alert colour. */
function ModeCards({ mode, onPick, disabled }) {
  const { t } = useTranslation();
  return (
    <div
      role="group"
      aria-label={t("permissions:settings.modeLabel")}
      className="grid gap-3 sm:grid-cols-3"
    >
      {PERMISSION_MODES.map((value) => {
        const pressed = value === mode;
        const danger = value === "never_ask";
        return (
          <button
            key={value}
            type="button"
            data-testid={`permission-mode-${value}`}
            aria-pressed={pressed}
            disabled={disabled}
            onClick={() => {
              if (!pressed) onPick(value);
            }}
            className={`rounded-xl border p-3.5 text-left transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
              pressed
                ? danger
                  ? "border-red-400/50 bg-red-500/10"
                  : "border-[color-mix(in_srgb,var(--fit-good)_60%,transparent)] bg-emerald-500/10"
                : "border-[var(--line)] hover:border-[var(--line-strong)]"
            }`}
          >
            <span
              className={`block text-[14px] font-medium ${
                danger ? "text-red-300" : pressed ? "text-[var(--fit-good)]" : "text-[var(--ink)]"
              }`}
            >
              {t(`permissions:modes.${value}.label`)}
            </span>
            <span
              className={`mt-1.5 block text-[12px] leading-relaxed ${
                danger ? "text-red-300/75" : "text-[var(--ink-dim)]"
              }`}
            >
              {t(`permissions:modes.${value}.description`)}
            </span>
          </button>
        );
      })}
    </div>
  );
}

ModeCards.propTypes = {
  mode: PropTypes.string,
  onPick: PropTypes.func.isRequired,
  disabled: PropTypes.bool,
};

/** The global rules, grouped, in a list of bounded height that scrolls. */
function RuleList({ rules, onDecide, disabled }) {
  const { t } = useTranslation();
  const decisionOptions = (toolKey) =>
    decisionsFor(toolKey).map((decision) => ({
      value: decision,
      label: t(`permissions:decisions.${decision}`),
      testId: `permission-rule-${decision}`,
      tone: DECISION_TONES[decision],
    }));
  return (
    <div
      aria-label={t("permissions:settings.rulesLabel")}
      role="region"
      className="max-h-80 overflow-y-auto custom-scroll rounded-xl border border-[var(--line)]"
    >
      {groupRules(rules).map(({ group, rules: grouped }) => (
        <div key={group}>
          <h3 className="border-b border-[var(--line)] px-4 pb-2 pt-3 text-[11px] font-semibold uppercase tracking-[0.12em] text-[var(--ink-faint)]">
            {groupLabel(group)}
          </h3>
          {grouped.map((rule) => {
            const { label, hint } = ruleWords(rule);
            return (
              <div
                key={rule.tool_key}
                data-testid="permission-rule"
                data-tool-key={rule.tool_key}
                className="flex items-center justify-between gap-4 border-b border-[var(--line)] px-4 py-3 last:border-b-0"
              >
                <div className="min-w-0">
                  <div className="text-[14px] text-[var(--ink)]">{label}</div>
                  {hint && <div className="text-[12px] text-[var(--ink-faint)]">{hint}</div>}
                </div>
                <SegmentedControl
                  size="sm"
                  label={label}
                  options={decisionOptions(rule.tool_key)}
                  value={rule.decision}
                  onChange={(decision) => onDecide(rule.tool_key, decision)}
                  disabled={disabled}
                />
              </div>
            );
          })}
        </div>
      ))}
    </div>
  );
}

RuleList.propTypes = {
  rules: PropTypes.arrayOf(
    PropTypes.shape({
      tool_key: PropTypes.string.isRequired,
      group: PropTypes.string,
      decision: PropTypes.string,
      origin: PropTypes.shape({ server: PropTypes.string, tool: PropTypes.string }),
    })
  ).isRequired,
  onDecide: PropTypes.func.isRequired,
  disabled: PropTypes.bool,
};

/**
 * The Settings page's "Agent permissions" card: the permission mode and a rule
 * per tool (`GET/PUT /permissions/`), for every conversation that sets none of
 * its own. A change is shown at once and sent as a partial PUT; the answer is
 * what the card shows next, and a failed save puts back what was there and
 * says so (the API client records the failure).
 */
const PermissionsSettingsCard = forwardRef(function PermissionsSettingsCard(_props, ref) {
  const { t } = useTranslation();
  const [state, setState] = useState(null);
  const [loadFailed, setLoadFailed] = useState(false);
  const [saveFailed, setSaveFailed] = useState(false);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    let live = true;
    apiClient.get("/permissions/").then(
      (body) => {
        if (live) setState(body);
      },
      () => {
        // The API client recorded the failure; the card says it.
        if (live) setLoadFailed(true);
      }
    );
    return () => {
      live = false;
    };
  }, []);

  const save = async (change, optimistic) => {
    const previous = state;
    setState(optimistic);
    setSaveFailed(false);
    setSaving(true);
    try {
      setState(await apiClient.put("/permissions/", change));
    } catch {
      // The API client recorded the failure; what was there comes back.
      setState(previous);
      setSaveFailed(true);
    } finally {
      setSaving(false);
    }
  };

  const pickMode = (mode) => save({ mode }, { ...state, mode });
  const decide = (toolKey, decision) =>
    save(
      { rules: [{ tool_key: toolKey, decision }] },
      {
        ...state,
        rules: state.rules.map((rule) =>
          rule.tool_key === toolKey ? { ...rule, decision } : rule
        ),
      }
    );

  return (
    <div ref={ref} data-testid="settings-permissions" className="scroll-mt-6">
      <SettingsCard
        icon={<ShieldCheck className="w-5 h-5 text-[var(--fit-good)]" />}
        title={t("permissions:settings.title")}
        description={t("permissions:settings.description")}
      >
        <div className="-ml-14 flex flex-col gap-4">
          {loadFailed && (
            <p role="alert" className="text-[12px] text-red-300/90">
              {t("permissions:settings.loadFailed")}
            </p>
          )}
          {state && (
            <>
              <ModeCards mode={state.mode} onPick={pickMode} disabled={saving} />
              <RuleList rules={state.rules ?? []} onDecide={decide} disabled={saving} />
            </>
          )}
          {saveFailed && (
            <p role="alert" className="text-[12px] text-red-300/90">
              {t("permissions:settings.saveFailed")}
            </p>
          )}
        </div>
      </SettingsCard>
    </div>
  );
});

export default PermissionsSettingsCard;
