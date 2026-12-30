import React, { useCallback, useEffect, useState } from "react";
import { Database } from "lucide-react";
import { useTranslation } from "react-i18next";
import apiClient from "../services/api/client";
import SettingsCard from "./SettingsCard";
import ConfirmDialog from "./modals/ConfirmDialog";
import { formatBytes } from "../utils/formatBytes";
import { failureForLog, requestErrorText } from "../utils/apiErrors";
import { createLogger } from "../utils/logger";

const log = createLogger("EmbeddingModelCard");

const PATH = "/knowledge_base/embedding-model";
const POLL_MS = 2000;

/**
 * The Settings card of the Knowledge Base's embedding model (#929): what it is
 * for, whether it is on this computer, what it takes on disk, and its deletion.
 * Where the model ships with the app (Windows, Linux) there is nothing to
 * delete. After a deletion the app is in its "model missing" state: the
 * Knowledge Base page and the conversation banner offer the download.
 */
export default function EmbeddingModelCard() {
  const { t } = useTranslation();
  const [details, setDetails] = useState(null);
  const [confirming, setConfirming] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState(null);

  // The fresh details, or null when they could not be read (the card then
  // keeps what it showed).
  const refresh = useCallback(async () => {
    try {
      const next = await apiClient.get(PATH);
      setDetails(next);
      return next;
    } catch (err) {
      log.error("Embedding model details request failed", failureForLog(err));
      setError(requestErrorText(err));
      return null;
    }
  }, []);

  useEffect(() => {
    // refresh sets state only once the request has answered.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    refresh();
  }, [refresh]);

  const downloading = Boolean(details?.downloading);
  useEffect(() => {
    if (!downloading) return undefined;
    const id = setInterval(refresh, POLL_MS);
    return () => clearInterval(id);
  }, [downloading, refresh]);

  const askToDelete = async () => {
    setError(null);
    // The confirmation counts the knowledge bases as they are now.
    if (await refresh()) setConfirming(true);
  };

  const handleDelete = async () => {
    setConfirming(false);
    setDeleting(true);
    try {
      setDetails(await apiClient.delete(PATH));
    } catch (err) {
      log.info("Embedding model deletion refused or failed", failureForLog(err));
      await refresh();
      setError(requestErrorText(err));
    } finally {
      setDeleting(false);
    }
  };

  const size = formatBytes(details?.size_bytes ?? 0);

  const statusText = () => {
    if (details.bundled) {
      return details.available
        ? t("settings:embeddingModel.bundled", { size })
        : t("settings:embeddingModel.bundledMissing");
    }
    if (deleting) return t("settings:embeddingModel.deleting");
    if (details.downloading) return t("settings:embeddingModel.downloading");
    if (details.available) return t("settings:embeddingModel.present", { size });
    if (details.size_bytes > 0) return t("settings:embeddingModel.incomplete", { size });
    return t("settings:embeddingModel.absent");
  };

  const deletable =
    details &&
    !details.bundled &&
    !details.downloading &&
    (details.available || details.size_bytes > 0);

  const knowledgeBases = details?.knowledge_bases ?? 0;

  return (
    <>
      <SettingsCard
        icon={<Database className="w-5 h-5 text-[var(--fit-good)]" />}
        title={t("settings:embeddingModel.title")}
        description={t("settings:embeddingModel.description")}
        control={
          deletable ? (
            <button
              type="button"
              data-testid="embedding-model-delete"
              onClick={askToDelete}
              disabled={deleting}
              className="text-[13px] rounded-lg border border-[var(--line)] bg-[var(--canvas)] text-[var(--ink)] px-3 py-1.5 hover:border-red-400/60 hover:text-red-300 focus:outline-none focus:border-red-400/60 transition-colors whitespace-nowrap disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {t("common:actions.delete")}
            </button>
          ) : null
        }
      >
        {details && (
          <p data-testid="embedding-model-status" className="text-[13px] text-[var(--ink)]">
            {statusText()}
          </p>
        )}
        {error && (
          <p role="alert" className="text-[12px] text-amber-200 mt-2">
            {error}
          </p>
        )}
      </SettingsCard>
      <ConfirmDialog
        isOpen={confirming}
        title={t("settings:embeddingModel.confirm.title")}
        message={t("settings:embeddingModel.confirm.message", {
          size,
          consequence: knowledgeBases
            ? t("settings:embeddingModel.confirm.knowledgeBases", { count: knowledgeBases })
            : t("settings:embeddingModel.confirm.noKnowledgeBase"),
        })}
        confirmLabel={t("common:actions.delete")}
        onConfirm={handleDelete}
        onClose={() => setConfirming(false)}
        testId="embedding-model-dialog"
      />
    </>
  );
}
