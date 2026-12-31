import React, { useCallback, useRef, useState } from "react";
import PropTypes from "prop-types";
import { FolderOpen, History, Trash2 } from "lucide-react";
import { useTranslation } from "react-i18next";
import SettingsCard from "../SettingsCard";
import ToggleSwitch from "../ToggleSwitch";
import ConfirmDialog from "../modals/ConfirmDialog";
import apiClient from "../../services/api/client";
import MemoryList from "./MemoryList";

/**
 * The Settings page's Memory card (#578): the general switch
 * (`agent_memory_enabled`), the one for cloud models (`cloud_memory_enabled`,
 * #901, off unless the user turns it on), the global memory's list with its search, "Open
 * the folder" and "Forget everything", confirmed: every memory, whatever the
 * search shows, and never over an edit not saved. Off, the memories stay and
 * can still be read, corrected and forgotten here.
 */
export default function MemorySettingsCard({ settings, loading, updateSettings }) {
  const { t } = useTranslation();
  const [refreshKey, setRefreshKey] = useState(0);
  const [everything, setEverything] = useState(0);
  // How many times "Forget everything" waited for the edit under way.
  const [blocked, setBlocked] = useState(0);
  const dirtyRef = useRef(false);
  const hearDirty = useCallback((dirty) => {
    dirtyRef.current = dirty;
    if (!dirty) setBlocked(0);
  }, []);
  const [confirming, setConfirming] = useState(false);
  const [notice, setNotice] = useState(null);

  const save = async (patch) => {
    try {
      await updateSettings(patch);
    } catch {
      // Already recorded by the hook; the switch keeps what is saved.
    }
  };
  const openFolder = async () => {
    setNotice((await window.memoryAPI?.openFolder(null)) ? null : t("memory:card.folderFailed"));
  };
  const askForgetAll = () => {
    if (dirtyRef.current) setBlocked((count) => count + 1);
    else setConfirming(true);
  };
  const forgetAll = async () => {
    setConfirming(false);
    try {
      const { left } = await apiClient.delete("/memory/");
      setNotice(left > 0 ? t("memory:card.left", { count: left }) : null);
    } catch {
      // The API client recorded the failure; the card says it.
      setNotice(t("memory:errors.failed"));
    }
    setRefreshKey((key) => key + 1);
  };

  return (
    <div data-testid="settings-memory">
      <SettingsCard
        icon={<History className="w-5 h-5 text-[var(--fit-good)]" />}
        title={t("memory:title")}
        description={t("memory:card.description")}
      >
        <div className="-ml-14 flex flex-col gap-4">
          <div className="flex items-center justify-between gap-4 rounded-xl border border-[var(--line)] px-4 py-3">
            <div>
              <div className="text-[14px] text-[var(--ink)]">{t("memory:card.switch")}</div>
              <div className="text-[12px] text-[var(--ink-faint)]">
                {t("memory:card.switchHint")}
              </div>
            </div>
            <ToggleSwitch
              checked={settings?.agent_memory_enabled ?? true}
              onChange={(next) => save({ agent_memory_enabled: next })}
              label={t("memory:card.switch")}
              disabled={loading}
            />
          </div>
          <div
            data-testid="memory-cloud"
            className="flex items-center justify-between gap-4 rounded-xl border border-[var(--line)] px-4 py-3"
          >
            <div>
              <div className="text-[14px] text-[var(--ink)]">{t("memory:card.cloudSwitch")}</div>
              <div className="text-[12px] text-[var(--ink-faint)]">
                {t("memory:card.cloudSwitchHint")}
              </div>
            </div>
            <ToggleSwitch
              checked={
                (settings?.agent_memory_enabled ?? true) &&
                (settings?.cloud_memory_enabled ?? false)
              }
              onChange={(next) => save({ cloud_memory_enabled: next })}
              label={t("memory:card.cloudSwitch")}
              disabled={loading || settings?.agent_memory_enabled === false}
            />
          </div>
          <MemoryList
            searchable
            refreshKey={refreshKey}
            blocked={blocked}
            onDirty={hearDirty}
            onEverything={setEverything}
            actions={
              <span className="flex items-center gap-4 text-[13px]">
                <button
                  type="button"
                  data-testid="memory-open-folder"
                  onClick={openFolder}
                  className="flex items-center gap-1.5 text-[var(--ink-dim)] hover:text-[var(--ink)] transition-colors"
                >
                  <FolderOpen className="h-4 w-4" aria-hidden />
                  {t("memory:card.openFolder")}
                </button>
                <button
                  type="button"
                  data-testid="memory-forget-all"
                  disabled={everything === 0}
                  onClick={askForgetAll}
                  className="flex items-center gap-1.5 text-red-300/90 hover:text-red-200 transition-colors disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <Trash2 className="h-4 w-4" aria-hidden />
                  {t("memory:card.forgetAll")}
                </button>
              </span>
            }
          />
          {notice && (
            <p role="alert" className="text-[12px] text-red-300/90">
              {notice}
            </p>
          )}
        </div>
      </SettingsCard>
      <ConfirmDialog
        testId="memory-forget-all-dialog"
        isOpen={confirming}
        danger
        title={t("memory:card.forgetAllTitle")}
        message={t("memory:card.forgetAllBody", { count: everything })}
        confirmLabel={t("memory:card.forgetAll")}
        onConfirm={forgetAll}
        onClose={() => setConfirming(false)}
      />
    </div>
  );
}

MemorySettingsCard.propTypes = {
  settings: PropTypes.shape({
    agent_memory_enabled: PropTypes.bool,
    cloud_memory_enabled: PropTypes.bool,
  }),
  loading: PropTypes.bool,
  updateSettings: PropTypes.func.isRequired,
};
