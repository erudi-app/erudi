import React, { useEffect, useState } from "react";
import PropTypes from "prop-types";
import { useNavigate } from "react-router-dom";
import { useTranslation } from "react-i18next";
import SegmentedControl from "../SegmentedControl";
import apiClient from "../../services/api/client";
import { PERMISSION_MODES, toolLabel } from "../../utils/permissions";
import { SETTINGS_PATH } from "../../utils/routes";

// What the Settings page reads to scroll to its permissions card.
export const SETTINGS_FOCUS_PERMISSIONS = "permissions";

const headingClass = "text-[0.72rem] uppercase tracking-wide font-semibold text-gray-300/80 mb-1.5";
const labelClass = "mb-1.5 text-[11px] uppercase tracking-wide text-gray-400";

/** The three modes as segmented options; Never ask in the alert colour. */
function useModeOptions() {
  const { t } = useTranslation();
  return PERMISSION_MODES.map((mode) => ({
    value: mode,
    label: t(`permissions:modes.${mode}.label`),
    testId: `conversation-permission-mode-${mode}`,
    tone: mode === "never_ask" ? "danger" : "good",
  }));
}

/**
 * The new conversation's permission mode, in the settings window of the
 * draft: the global mode (`GET /permissions/`) until the user picks one
 * (`value`, null until then), which `onChange` hands to the draft and the
 * creation carries. No rules: a rule needs the conversation.
 */
export function DraftPermissionMode({ value, onChange }) {
  const { t } = useTranslation();
  const [globalMode, setGlobalMode] = useState(null);
  const options = useModeOptions();

  useEffect(() => {
    let live = true;
    apiClient.get("/permissions/").then(
      (body) => {
        if (live) setGlobalMode(body?.mode ?? null);
      },
      () => {
        // The API client recorded the failure; the control still takes a pick.
      }
    );
    return () => {
      live = false;
    };
  }, []);

  return (
    <section
      data-testid="conversation-permissions"
      data-draft="true"
      aria-label={t("permissions:conversation.title")}
    >
      <div className={headingClass}>{t("permissions:conversation.title")}</div>
      <div className={labelClass}>{t("permissions:conversation.modeLabel")}</div>
      <SegmentedControl
        label={t("permissions:conversation.modeLabel")}
        options={options}
        value={value ?? globalMode ?? undefined}
        onChange={onChange}
      />
    </section>
  );
}

DraftPermissionMode.propTypes = {
  value: PropTypes.oneOf([...PERMISSION_MODES, null]),
  onChange: PropTypes.func.isRequired,
};

/**
 * One conversation's permissions (`GET/PUT /conversations/{id}/permissions`):
 * its mode (the effective one is pressed; picking one sets the
 * conversation's own), the rules set for it alone with a Remove each (a PUT
 * whose decision is null), and a link to every rule in Settings. Shared by the
 * conversation settings window (`variant` "section": with its heading) and
 * the window the permissions command opens (`variant` "window": the window's
 * title says it).
 * A mode change that refused a card waiting in the conversation answers
 * `settled: true`: `onSettled` reads the conversation again. `onNavigate` runs
 * before the link leaves the page (the window closes).
 */
export default function ConversationPermissions({
  conversationId,
  onSettled,
  onNavigate,
  variant = "section",
}) {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const [state, setState] = useState(null);
  const [loadFailed, setLoadFailed] = useState(false);
  const [saveFailed, setSaveFailed] = useState(false);
  const [saving, setSaving] = useState(false);
  const path = `/conversations/${conversationId}/permissions`;

  // Read once per conversation: the callers mount one per conversation id.
  useEffect(() => {
    let live = true;
    apiClient.get(path).then(
      (body) => {
        if (live) setState(body);
      },
      () => {
        // The API client recorded the failure; the section says it.
        if (live) setLoadFailed(true);
      }
    );
    return () => {
      live = false;
    };
  }, [path]);

  const save = async (change) => {
    setSaveFailed(false);
    setSaving(true);
    try {
      const body = await apiClient.put(path, change);
      setState(body);
      if (body?.settled) onSettled?.();
    } catch {
      // The API client recorded the failure; the section says it.
      setSaveFailed(true);
    } finally {
      setSaving(false);
    }
  };

  const modeOptions = useModeOptions();
  const rules = state?.rules ?? [];

  return (
    <section
      data-testid="conversation-permissions"
      aria-label={t("permissions:conversation.title")}
    >
      {/* Labelled like the window's other fields, not a heading. */}
      {variant === "section" && (
        <div className={headingClass}>{t("permissions:conversation.title")}</div>
      )}
      {loadFailed && (
        <p role="alert" className="text-xs text-red-300/90">
          {t("permissions:conversation.loadFailed")}
        </p>
      )}
      {state && (
        <div className="flex flex-col gap-4">
          <div>
            <div className="mb-1.5 text-[11px] uppercase tracking-wide text-gray-400">
              {t("permissions:conversation.modeLabel")}
            </div>
            <SegmentedControl
              label={t("permissions:conversation.modeLabel")}
              options={modeOptions}
              value={state.effective_mode ?? state.mode ?? undefined}
              onChange={(mode) => save({ mode })}
              disabled={saving}
            />
          </div>
          <div>
            <div className="mb-1.5 text-[11px] uppercase tracking-wide text-gray-400">
              {t("permissions:conversation.rulesTitle")}
            </div>
            {rules.length === 0 ? (
              <p className="text-[13px] text-gray-400">{t("permissions:conversation.noRules")}</p>
            ) : (
              <ul className="flex flex-col">
                {rules.map((rule) => {
                  const label = toolLabel(rule.tool_key);
                  return (
                    <li
                      key={rule.tool_key}
                      data-testid="conversation-permission-rule"
                      data-tool-key={rule.tool_key}
                      className="flex items-center justify-between gap-3 border-b border-white/10 py-2 text-[13px] last:border-b-0"
                    >
                      <span className="min-w-0 truncate text-gray-100">{label}</span>
                      <span className="flex shrink-0 items-center gap-3">
                        <span className="text-gray-400">
                          {t(`permissions:decisions.${rule.decision}`)}
                        </span>
                        <button
                          type="button"
                          data-testid="conversation-permission-rule-remove"
                          aria-label={t("permissions:conversation.removeLabel", { tool: label })}
                          disabled={saving}
                          onClick={() =>
                            save({ rules: [{ tool_key: rule.tool_key, decision: null }] })
                          }
                          className="text-gray-200 underline hover:text-white disabled:opacity-50"
                        >
                          {t("permissions:conversation.remove")}
                        </button>
                      </span>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        </div>
      )}
      {saveFailed && (
        <p role="alert" className="mt-2 text-xs text-red-300/90">
          {t("permissions:conversation.saveFailed")}
        </p>
      )}
      <button
        type="button"
        data-testid={
          variant === "window"
            ? "permissions-window-settings-link"
            : "conversation-permissions-settings-link"
        }
        onClick={() => {
          onNavigate?.();
          navigate(SETTINGS_PATH, { state: { focus: SETTINGS_FOCUS_PERMISSIONS } });
        }}
        className="mt-3 text-[13px] text-[var(--fit-good)] underline underline-offset-2 hover:text-emerald-200"
      >
        {t("permissions:conversation.allRules")}
      </button>
    </section>
  );
}

ConversationPermissions.propTypes = {
  conversationId: PropTypes.oneOfType([PropTypes.string, PropTypes.number]).isRequired,
  onSettled: PropTypes.func,
  onNavigate: PropTypes.func,
  variant: PropTypes.oneOf(["section", "window"]),
};
