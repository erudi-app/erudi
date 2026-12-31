import React, { useEffect, useState } from "react";
import PropTypes from "prop-types";
import { useNavigate } from "react-router-dom";
import { useTranslation } from "react-i18next";
import DiffersMark from "../DiffersMark";
import SegmentedControl from "../SegmentedControl";
import apiClient from "../../services/api/client";
import { PERMISSION_MODES, ruleWords } from "../../utils/permissions";
import { SETTINGS_PATH } from "../../utils/routes";

// What the Settings page reads to scroll to its permissions card.
export const SETTINGS_FOCUS_PERMISSIONS = "permissions";

const headingClass = "text-[0.72rem] uppercase tracking-wide font-semibold text-gray-300/80 mb-1.5";
const labelClass = "mb-1.5 text-[11px] uppercase tracking-wide text-gray-400";

const permissionsPath = (id) => `/conversations/${id}/permissions`;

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

/** Whether the conversations are the panels of the Arena (each has its label). */
export const isEveryPanel = (conversations) => conversations.some(({ label }) => label);

// The rules set for one conversation alone, a Remove on each.
function RulesList({ rules, none, saving, onRemove }) {
  const { t } = useTranslation();
  if (rules.length === 0) {
    return <p className="text-[13px] text-gray-400">{none}</p>;
  }
  return (
    <ul className="flex flex-col">
      {rules.map((rule) => {
        const words = ruleWords(rule);
        const label = rule.origin ? `${words.hint} · ${words.label}` : words.label;
        return (
          <li
            key={rule.tool_key}
            data-testid="conversation-permission-rule"
            data-tool-key={rule.tool_key}
            className="flex items-center justify-between gap-3 border-b border-white/10 py-2 text-[13px] last:border-b-0"
          >
            <span className="min-w-0 truncate text-gray-100">{label}</span>
            <span className="flex shrink-0 items-center gap-3">
              <span className="text-gray-400">{t(`permissions:decisions.${rule.decision}`)}</span>
              <button
                type="button"
                data-testid="conversation-permission-rule-remove"
                aria-label={t("permissions:conversation.removeLabel", { tool: label })}
                disabled={saving}
                onClick={() => onRemove(rule.tool_key)}
                className="text-gray-200 underline hover:text-white disabled:opacity-50"
              >
                {t("permissions:conversation.remove")}
              </button>
            </span>
          </li>
        );
      })}
    </ul>
  );
}

RulesList.propTypes = {
  rules: PropTypes.array.isRequired,
  none: PropTypes.string.isRequired,
  saving: PropTypes.bool.isRequired,
  onRemove: PropTypes.func.isRequired,
};

/**
 * One conversation's permissions (`GET/PUT /conversations/{id}/permissions`):
 * its mode (the effective one is pressed; picking one sets the
 * conversation's own), the rules set for it alone with a Remove each (a PUT
 * whose decision is null), and a link to every rule in Settings. Shared by the
 * conversation settings window (`variant` "section": with its heading) and
 * the window the permissions command opens (`variant` "window": the window's
 * title says it).
 * The Arena's composer gives several `conversations` (`{id, label}`, one per
 * panel): the mode picked is every one's (none is pressed while they differ),
 * and the rules are listed under each label.
 * A mode change that refused a card waiting in a conversation answers
 * `settled: true`: `onSettled(id)` reads it again. `onModePicked(id, mode)`
 * hears each mode saved. `onNavigate` runs before the link leaves the page (the
 * window closes).
 */
export default function ConversationPermissions({
  conversations,
  onSettled,
  onModePicked,
  onNavigate,
  variant = "section",
}) {
  const { t } = useTranslation();
  const navigate = useNavigate();
  // What the backend holds, by conversation id; null until every one is read.
  const [states, setStates] = useState(null);
  const [loadFailed, setLoadFailed] = useState(false);
  const [saveFailed, setSaveFailed] = useState(false);
  const [saving, setSaving] = useState(false);
  // Read once per opening: the callers mount one per list of conversations.
  const ids = conversations.map(({ id }) => id).join(" ");
  useEffect(() => {
    let live = true;
    Promise.all(
      ids.split(" ").map(async (id) => [id, await apiClient.get(permissionsPath(id))])
    ).then(
      (read) => {
        if (live) setStates(Object.fromEntries(read));
      },
      () => {
        // The API client recorded the failure; the section says it.
        if (live) setLoadFailed(true);
      }
    );
    return () => {
      live = false;
    };
  }, [ids]);

  // One save per conversation it concerns; one that fails is said, the others
  // stand.
  const save = async (concerned, change) => {
    setSaveFailed(false);
    setSaving(true);
    await Promise.all(
      concerned.map(async ({ id }) => {
        try {
          const body = await apiClient.put(permissionsPath(id), change);
          setStates((prev) => ({ ...prev, [id]: body }));
          if (change.mode) onModePicked?.(id, change.mode);
          if (body?.settled) onSettled?.(id);
        } catch {
          // The API client recorded the failure; the section says it.
          setSaveFailed(true);
        }
      })
    );
    setSaving(false);
  };

  const everyPanel = isEveryPanel(conversations);
  const modeOptions = useModeOptions();
  const modes = new Set(
    Object.values(states ?? {}).map((state) => state?.effective_mode ?? state?.mode ?? undefined)
  );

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
      {states && (
        <div className="flex flex-col gap-4">
          <div>
            <div className={`${labelClass} flex items-center gap-2`}>
              {t("permissions:conversation.modeLabel")}
              {modes.size > 1 && (
                <>
                  <DiffersMark value={undefined} />
                  <span className="sr-only">{t("arena:everyPanel.differ")}</span>
                </>
              )}
            </div>
            <SegmentedControl
              label={t("permissions:conversation.modeLabel")}
              options={modeOptions}
              value={modes.size === 1 ? [...modes][0] : undefined}
              onChange={(mode) => save(conversations, { mode })}
              disabled={saving}
            />
          </div>
          <div>
            <div className={labelClass}>
              {t(everyPanel ? "arena:everyPanel.rules" : "permissions:conversation.rulesTitle")}
            </div>
            {conversations.map(({ id, label }) => (
              <div key={id} className="[&+&]:mt-3">
                {label && <div className="truncate text-[13px] text-emerald-300">{label}</div>}
                <RulesList
                  rules={states[id]?.rules ?? []}
                  none={t(
                    everyPanel ? "arena:everyPanel.noRules" : "permissions:conversation.noRules"
                  )}
                  saving={saving}
                  onRemove={(toolKey) =>
                    save([{ id }], { rules: [{ tool_key: toolKey, decision: null }] })
                  }
                />
              </div>
            ))}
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

// The conversations a window is about: one, or one per panel of the Arena.
export const CONVERSATIONS_SHAPE = PropTypes.arrayOf(
  PropTypes.shape({
    id: PropTypes.oneOfType([PropTypes.string, PropTypes.number]).isRequired,
    label: PropTypes.string,
  })
);

ConversationPermissions.propTypes = {
  conversations: CONVERSATIONS_SHAPE.isRequired,
  onSettled: PropTypes.func,
  onModePicked: PropTypes.func,
  onNavigate: PropTypes.func,
  variant: PropTypes.oneOf(["section", "window"]),
};
