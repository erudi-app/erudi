import React, { useCallback, useEffect, useRef } from "react";
import { useLocation } from "react-router-dom";
import { Bell, Brain, Cpu, Globe, Languages, ScrollText, ShieldCheck, Timer } from "lucide-react";
import { useTranslation } from "react-i18next";
import EmbeddingModelCard from "../components/EmbeddingModelCard";
import SettingsCard from "../components/SettingsCard";
import ToggleSwitch from "../components/ToggleSwitch";
import UpdatePreferencesCard from "../components/UpdatePreferencesCard";
import UpdatesCard from "../components/UpdatesCard";
import McpSettingsCard from "../components/mcp/McpSettingsCard";
import { SETTINGS_FOCUS_MCP } from "../components/mcp/ConversationMcp";
import MemorySettingsCard from "../components/memory/MemorySettingsCard";
import ProvidersCard from "../components/providers/ProvidersCard";
import SkillsSettingsCard from "../components/skills/SkillsSettingsCard";
import PermissionsSettingsCard from "../components/permissions/PermissionsSettingsCard";
import { SETTINGS_FOCUS_PERMISSIONS } from "../components/permissions/ConversationPermissions";
import EngineSwitchConfirmation from "../components/modals/EngineSwitchConfirmation";
import { useUserSettings, useAppStartupInfo } from "../shared/hooks/api";
import { useEngineSwitch } from "../shared/hooks/useEngineSwitch";
import { setAppLanguage } from "../i18n";
import { notifySystemNotifications } from "../utils/systemNotifications";
import { LANGUAGE_NAMES, SUPPORTED_LANGUAGES } from "../i18n/languages";
import { REASONING_EFFORT_LEVELS, DEFAULT_REASONING_EFFORT } from "../utils/reasoningEffort";
import {
  COMPACTION_THRESHOLDS,
  DEFAULT_COMPACTION_THRESHOLD,
  formatCompactionThreshold,
} from "../utils/compactionThreshold";

// The privacy page lives in the documentation, published on www.erudi.app, so
// every claim on it can point at the code that backs it. The window-open
// handler in main.js routes target="_blank" links to the system browser.
export const PRIVACY_PAGE_URL = "https://www.erudi.app/open-source/desktop/docs/privacy";

// How long an unused model stays loaded, in minutes, in the order the card
// offers them; 0 is Never (#619). The backend accepts exactly these.
const IDLE_UNLOAD_MINUTES = [5, 15, 30, 60, 0];
const DEFAULT_IDLE_UNLOAD_MINUTES = 5;

/**
 * Whether the Inference engine card belongs on this machine (#511).
 *
 * The preference only does anything on the CUDA leg -- the backend applies it
 * at boot only when the running engine is `CUDA_Engine`, so the card is shown
 * only where that choice is real: a machine currently running the CUDA
 * engine, or one that a previous choice pinned back to the processor from
 * CUDA (`backend_type` becomes `"cpu"` in that case too, since it reports the
 * running engine, not the raw hardware). Without the second half, pinning the
 * processor on a CUDA machine would strand the user with no way back to
 * Automatic. On macOS `backend_type` is `"mlx"`, so the card never appears
 * there, whatever the stored preference. `backendType` is `null`/`undefined`
 * while `/hardware/app_startup` is still loading or failed to load, and the
 * card stays hidden in that case too.
 */
export function showsInferenceEngineSetting(backendType, inferenceBackend) {
  return backendType === "cuda" || (backendType === "cpu" && inferenceBackend === "cpu");
}

/**
 * App-wide settings page (gear icon in the sidebar rail).
 *
 * Sections: the global Web Search default (#310), the agent's permissions
 * (its mode and a rule per tool, `PermissionsSettingsCard`; a conversation's
 * "All the rules in Settings" link lands here scrolled to it), what the agent
 * remembers (`MemorySettingsCard`, #578), its skills (`SkillsSettingsCard`, #542), its external
 * tools (`McpSettingsCard`, #543, reached as the permissions are), the cloud providers and their
 * models (`ProvidersCard`, #901), the defaults new
 * conversations copy (reasoning effort, compaction threshold #607), how long
 * an unused model stays loaded (#619, applied by the backend at once), the
 * Knowledge Base's embedding model (`EmbeddingModelCard`, #929), the
 * System notifications switch (handed to the Electron main process, which
 * shows them; on by default, the badges ignore it), the
 * three update switches (#563), the manual update controls (#571), the inference
 * engine and the application language (#385). Enabling web search lets
 * tool-capable models search the web; the searched query is sent to external
 * search engines, so it ships OFF by default and new conversations inherit
 * whatever the user picks here (each conversation then owns its own toggle).
 * `UpdatePreferencesCard` holds the update switches -- Check for updates ships
 * ON (notify only), downloading and installing on their own are opt-ins -- and
 * hands them to the Electron main process, which owns electron-updater.
 * `UpdatesCard` sits under it and is the only place a check, a download or an
 * installation can be started by hand, whatever those switches say. The inference
 * engine defaults to Automatic (the hardware decides) and can be pinned to the
 * processor for a machine whose graphics card Erudi cannot drive; the backend
 * reads it once per boot, so changing it restarts the engine. This card only
 * appears on a machine currently running the CUDA engine, or one pinned back
 * to the processor from CUDA (see `showsInferenceEngineSetting`, #511) --
 * elsewhere the setting is a no-op the backend ignores, so it stays hidden.
 * Once a switch starts, the card stays, its select locked, until the restarted
 * backend has been re-read (`useEngineSwitch`): the running engine it is shown
 * for is stale until then. The language applies immediately through i18next and is persisted with the
 * other settings.
 */
export default function SettingsPage() {
  const { t, i18n } = useTranslation();
  const { settings, loading, updateSettings } = useUserSettings();
  const { startupInfo, refetchesAfterReady } = useAppStartupInfo();
  // A conversation's "All the rules in Settings" link opens the page on the
  // permissions card, and "Manage the servers in Settings" on the MCP one.
  const location = useLocation();
  const permissionsRef = useRef(null);
  const mcpRef = useRef(null);
  const focus = location.state?.focus ?? null;
  useEffect(() => {
    const refs = { [SETTINGS_FOCUS_PERMISSIONS]: permissionsRef, [SETTINGS_FOCUS_MCP]: mcpRef };
    refs[focus]?.current?.scrollIntoView?.({ block: "start" });
  }, [focus]);
  const persistInferenceBackend = useCallback(
    (next) => updateSettings({ inference_backend: next }),
    [updateSettings]
  );
  // The card's visibility follows the RUNNING engine, which is stale from the
  // switch until the restarted backend has been re-read: `pending` keeps the
  // card (and locks its select) for that whole window.
  const engineSwitch = useEngineSwitch({
    persist: persistInferenceBackend,
    settled: refetchesAfterReady,
  });
  const webSearchEnabled = settings?.web_search_enabled ?? false;
  const reasoningEffort = settings?.default_reasoning_effort ?? DEFAULT_REASONING_EFFORT;
  const compactionThreshold =
    settings?.default_compaction_threshold ?? DEFAULT_COMPACTION_THRESHOLD;
  const idleUnloadMinutes = settings?.idle_unload_minutes ?? DEFAULT_IDLE_UNLOAD_MINUTES;
  const systemNotificationsEnabled = settings?.system_notifications_enabled ?? true;
  const inferenceBackend = settings?.inference_backend ?? "auto";
  const showInferenceEngineSetting =
    engineSwitch.pending ||
    showsInferenceEngineSetting(startupInfo?.backend_type, inferenceBackend);

  // A failed settings write has exactly one owner: `useUserSettings` logs it
  // where the request is made, with the payload and the error. These handlers
  // catch to keep the rejection from escaping, and add nothing -- a second
  // record of the same failure is noise on the Diagnostics page, and the pair
  // reads as two defects.
  const handleWebSearchToggle = async (next) => {
    try {
      await updateSettings({ web_search_enabled: next });
    } catch {
      // Already recorded by the hook.
    }
  };

  const handleReasoningEffortChange = async (event) => {
    const next = event.target.value;
    try {
      await updateSettings({ default_reasoning_effort: next });
    } catch {
      // Already recorded by the hook.
    }
  };

  const handleCompactionThresholdChange = async (event) => {
    const next = Number(event.target.value);
    try {
      await updateSettings({ default_compaction_threshold: next });
    } catch {
      // Already recorded by the hook.
    }
  };

  const handleIdleUnloadChange = async (event) => {
    // The backend applies the delay to the running engine at once.
    const next = Number(event.target.value);
    try {
      await updateSettings({ idle_unload_minutes: next });
    } catch {
      // Already recorded by the hook.
    }
  };

  const handleSystemNotificationsToggle = async (next) => {
    try {
      const saved = await updateSettings({ system_notifications_enabled: next });
      // Main shows the notifications: it hears the saved value at once.
      notifySystemNotifications(saved?.system_notifications_enabled ?? next);
    } catch {
      // Already recorded by the hook; main keeps the value it had.
    }
  };

  const handleInferenceBackendChange = (event) => {
    // A failed write is recorded by `useUserSettings`, a failed restart by the
    // switch hook; the page has nothing to add to either. During a download
    // the hook asks first (`EngineSwitchConfirmation` below); the select stays
    // on the saved value until the switch goes through.
    engineSwitch.requestSwitch(event.target.value);
  };

  const handleLanguageChange = async (event) => {
    const next = event.target.value;
    // Switch the UI first so the change is instant; persistence follows.
    await setAppLanguage(next);
    try {
      await updateSettings({ language: next });
    } catch {
      // Already recorded by the hook.
    }
  };

  return (
    <div className="flex h-full bg-[#071b18]">
      <main className="flex-1 bg-[var(--canvas)] relative custom-scroll overflow-auto">
        <div className="mx-auto max-w-3xl px-8 py-10 space-y-9">
          <header className="rise">
            <span className="eyebrow">{t("settings:eyebrow")}</span>
            <h1
              data-testid="settings-title"
              className="text-2xl font-semibold text-[var(--ink)] tracking-tight mt-1.5"
            >
              {t("settings:title")}
            </h1>
            <p className="text-[13px] text-[var(--ink-dim)] mt-1.5">{t("settings:subtitle")}</p>
          </header>

          <SettingsCard
            icon={<Globe className="w-5 h-5 text-[var(--fit-good)]" />}
            title={t("settings:webSearch.title")}
            description={t("settings:webSearch.description")}
            note={t("settings:webSearch.note")}
            control={
              <ToggleSwitch
                checked={webSearchEnabled}
                onChange={handleWebSearchToggle}
                label={t("settings:webSearch.toggleLabel")}
                disabled={loading}
              />
            }
          />

          <ProvidersCard />

          <PermissionsSettingsCard ref={permissionsRef} />

          <SkillsSettingsCard />
          <McpSettingsCard ref={mcpRef} />

          <MemorySettingsCard
            settings={settings}
            loading={loading}
            updateSettings={updateSettings}
          />

          <SettingsCard
            icon={<Brain className="w-5 h-5 text-[var(--fit-good)]" />}
            title={t("settings:reasoningEffort.title")}
            description={t("settings:reasoningEffort.description")}
            note={t("settings:reasoningEffort.note")}
            control={
              <select
                aria-label={t("settings:reasoningEffort.selectLabel")}
                value={reasoningEffort}
                onChange={handleReasoningEffortChange}
                disabled={loading}
                className="text-[13px] rounded-lg border border-[var(--line)] bg-[var(--canvas)] text-[var(--ink)] px-3 py-1.5 focus:outline-none focus:border-[var(--fit-good)] transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {REASONING_EFFORT_LEVELS.map((level) => (
                  <option key={level} value={level}>
                    {t(`settings:reasoningEffort.levels.${level}`)}
                  </option>
                ))}
              </select>
            }
          />

          <SettingsCard
            icon={<ScrollText className="w-5 h-5 text-[var(--fit-good)]" />}
            title={t("settings:compactionThreshold.title")}
            description={t("settings:compactionThreshold.description")}
            note={t("settings:compactionThreshold.note")}
            control={
              <select
                aria-label={t("settings:compactionThreshold.selectLabel")}
                value={compactionThreshold}
                onChange={handleCompactionThresholdChange}
                disabled={loading}
                className="text-[13px] rounded-lg border border-[var(--line)] bg-[var(--canvas)] text-[var(--ink)] px-3 py-1.5 focus:outline-none focus:border-[var(--fit-good)] transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {COMPACTION_THRESHOLDS.map((value) => (
                  <option key={value} value={value}>
                    {formatCompactionThreshold(value)}
                  </option>
                ))}
              </select>
            }
          />

          <SettingsCard
            icon={<Timer className="w-5 h-5 text-[var(--fit-good)]" />}
            title={t("settings:idleUnload.title")}
            description={t("settings:idleUnload.description")}
            note={t("settings:idleUnload.note")}
            control={
              <select
                data-testid="settings-idle-unload"
                aria-label={t("settings:idleUnload.selectLabel")}
                value={idleUnloadMinutes}
                onChange={handleIdleUnloadChange}
                disabled={loading}
                className="text-[13px] rounded-lg border border-[var(--line)] bg-[var(--canvas)] text-[var(--ink)] px-3 py-1.5 focus:outline-none focus:border-[var(--fit-good)] transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {IDLE_UNLOAD_MINUTES.map((minutes) => (
                  <option key={minutes} value={minutes}>
                    {minutes
                      ? t("settings:idleUnload.minutes", { minutes })
                      : t("settings:idleUnload.never")}
                  </option>
                ))}
              </select>
            }
          />

          <EmbeddingModelCard />

          <SettingsCard
            icon={<Bell className="w-5 h-5 text-[var(--fit-good)]" />}
            title={t("settings:systemNotifications.title")}
            description={t("settings:systemNotifications.description")}
            note={t("settings:systemNotifications.note")}
            control={
              <ToggleSwitch
                checked={systemNotificationsEnabled}
                onChange={handleSystemNotificationsToggle}
                label={t("settings:systemNotifications.toggleLabel")}
                disabled={loading}
              />
            }
          />

          <UpdatePreferencesCard
            settings={settings}
            loading={loading}
            updateSettings={updateSettings}
          />

          <UpdatesCard />

          {showInferenceEngineSetting && (
            <SettingsCard
              icon={<Cpu className="w-5 h-5 text-[var(--fit-good)]" />}
              title={t("settings:inferenceBackend.title")}
              description={t("settings:inferenceBackend.description")}
              note={t("settings:inferenceBackend.note")}
              control={
                <select
                  data-testid="settings-inference-backend"
                  aria-label={t("settings:inferenceBackend.selectLabel")}
                  value={inferenceBackend}
                  onChange={handleInferenceBackendChange}
                  disabled={loading || engineSwitch.pending}
                  className="text-[13px] rounded-lg border border-[var(--line)] bg-[var(--canvas)] text-[var(--ink)] px-3 py-1.5 focus:outline-none focus:border-[var(--fit-good)] transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  <option value="auto">{t("settings:inferenceBackend.auto")}</option>
                  <option value="cpu">{t("settings:inferenceBackend.cpu")}</option>
                </select>
              }
            />
          )}

          {engineSwitch.waitingForDownload && (
            <p role="status" className="text-[12px] text-[var(--ink-dim)] -mt-2 px-1">
              {t("downloads:waitingForInstall")}
            </p>
          )}

          <EngineSwitchConfirmation
            isOpen={engineSwitch.confirming}
            onConfirm={engineSwitch.confirm}
            onCancel={engineSwitch.dismiss}
          />

          <SettingsCard
            icon={<Languages className="w-5 h-5 text-[var(--fit-good)]" />}
            title={t("settings:language.title")}
            description={t("settings:language.description")}
            note={t("settings:language.note")}
            control={
              <select
                data-testid="settings-language"
                aria-label={t("settings:language.selectLabel")}
                value={i18n.language}
                onChange={handleLanguageChange}
                disabled={loading}
                className="text-[13px] rounded-lg border border-[var(--line)] bg-[var(--canvas)] text-[var(--ink)] px-3 py-1.5 focus:outline-none focus:border-[var(--fit-good)] transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {SUPPORTED_LANGUAGES.map((code) => (
                  <option key={code} value={code} lang={code}>
                    {LANGUAGE_NAMES[code]}
                  </option>
                ))}
              </select>
            }
          />

          <SettingsCard
            icon={<ShieldCheck className="w-5 h-5 text-[var(--fit-good)]" />}
            title={t("settings:privacy.title")}
            description={t("settings:privacy.description")}
            note={t("settings:privacy.note")}
            control={
              <a
                href={PRIVACY_PAGE_URL}
                target="_blank"
                rel="noreferrer"
                className="inline-block text-[13px] rounded-lg border border-[var(--line)] bg-[var(--canvas)] text-[var(--ink)] px-3 py-1.5 hover:border-[var(--fit-good)] focus:outline-none focus:border-[var(--fit-good)] transition-colors whitespace-nowrap"
              >
                {t("settings:privacy.linkLabel")}
              </a>
            }
          />
        </div>
      </main>
    </div>
  );
}
