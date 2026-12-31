import React, { useCallback, useEffect, useState } from "react";
import { Cloud, Plus } from "lucide-react";
import { useTranslation } from "react-i18next";
import apiClient from "../../services/api/client";
import { checkProviders, useUnreachableProviders } from "../../utils/cloudModels";
import { failureText } from "../../utils/providers";
import { PRIMARY_BUTTON } from "./shared";
import ConfirmDialog from "../modals/ConfirmDialog";
import ProviderForm from "./ProviderForm";
import ProviderRow from "./ProviderRow";
import RetryNotice from "../RetryNotice";
import SettingsCard from "../SettingsCard";

/**
 * The Settings page's Cloud providers card (#901): the services the user
 * added, their models, and the form that adds or changes one. It says what
 * leaves the computer, and where a key is kept (`key_location`: the system's
 * credential store, or Erudi's own file where there is none).
 */
export default function ProvidersCard() {
  const { t } = useTranslation();
  const [providers, setProviders] = useState([]);
  const [keyLocation, setKeyLocation] = useState("system");
  const [loadFailed, setLoadFailed] = useState(false);
  // The provider whose models are shown; the one being edited, or "new".
  const [openId, setOpenId] = useState(null);
  const [editing, setEditing] = useState(null);
  const [deleting, setDeleting] = useState(null);
  const [error, setError] = useState(null);
  const unreachable = useUnreachableProviders();

  const load = useCallback(() => {
    apiClient.get("/providers/").then(
      (body) => {
        setProviders(body.providers);
        setKeyLocation(body.key_location);
        setLoadFailed(false);
        if (body.providers.length > 0) checkProviders();
      },
      // The API client recorded the failure; the card says it.
      () => setLoadFailed(true)
    );
  }, []);
  useEffect(() => {
    load();
  }, [load]);

  const replace = (saved) =>
    setProviders((all) => all.map((provider) => (provider.id === saved.id ? saved : provider)));
  const saved = (provider) => {
    if (editing === "new") {
      setProviders((all) => [...all, provider]);
      // Its models come next: which ones the picker shows, or their names.
      setOpenId(provider.id);
    } else {
      replace(provider);
    }
    setEditing(null);
    checkProviders();
  };
  const remove = async () => {
    const { id } = deleting;
    setDeleting(null);
    setError(null);
    try {
      await apiClient.delete(`/providers/${id}`);
      setProviders((all) => all.filter((provider) => provider.id !== id));
    } catch (failure) {
      setError(failureText(failure));
    }
  };

  return (
    <div data-testid="settings-providers">
      <SettingsCard
        icon={<Cloud className="w-5 h-5 text-[var(--fit-good)]" />}
        title={t("providers:title")}
        description={t("providers:description")}
        note={t("providers:leaves")}
        control={
          <button
            type="button"
            data-testid="provider-add"
            disabled={editing === "new"}
            onClick={() => setEditing("new")}
            className={PRIMARY_BUTTON}
          >
            <Plus aria-hidden className="h-4 w-4" />
            {t("providers:add")}
          </button>
        }
      >
        <div className="-ml-14 flex flex-col gap-4 empty:hidden">
          {loadFailed && <RetryNotice message={t("providers:loadFailed")} onRetry={load} />}
          {providers.length > 0 && (
            <ul className="divide-y divide-[var(--line)] rounded-xl border border-[var(--line)]">
              {providers.map((provider) =>
                editing === provider.id ? (
                  <li key={provider.id} className="p-3">
                    <ProviderForm
                      provider={provider}
                      keyLocation={keyLocation}
                      onSaved={saved}
                      onCancel={() => setEditing(null)}
                    />
                  </li>
                ) : (
                  <ProviderRow
                    key={provider.id}
                    provider={provider}
                    unreachable={unreachable[provider.id] ?? provider.reachable === false}
                    open={openId === provider.id}
                    onToggle={() => setOpenId((id) => (id === provider.id ? null : provider.id))}
                    onChange={replace}
                    onEdit={() => setEditing(provider.id)}
                    onDelete={() => setDeleting(provider)}
                  />
                )
              )}
            </ul>
          )}
          {error && (
            <p role="alert" className="text-[13px] text-red-300/90">
              {error}
            </p>
          )}
          {editing === "new" && (
            <ProviderForm
              keyLocation={keyLocation}
              onSaved={saved}
              onCancel={() => setEditing(null)}
            />
          )}
        </div>
      </SettingsCard>
      <ConfirmDialog
        testId="provider-delete-dialog"
        isOpen={deleting !== null}
        danger
        title={t("providers:delete.title", { name: deleting?.name ?? "" })}
        message={[
          deleting?.conversations
            ? t("providers:delete.bodyUsed", { count: deleting.conversations })
            : t("providers:delete.body"),
          deleting?.assistants && t("providers:delete.assistants", { count: deleting.assistants }),
        ]
          .filter(Boolean)
          .join(" ")}
        confirmLabel={t("providers:row.delete")}
        onConfirm={remove}
        onClose={() => setDeleting(null)}
      />
    </div>
  );
}
