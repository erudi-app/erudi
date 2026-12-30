import React, { useCallback, useEffect, useRef, useState } from "react";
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
// The deletion waits for the embedding request and the child start in progress
// (each bounded at two minutes by the backend), far past the client's default.
const DELETE_TIMEOUT_MS = 300000;

/** Whether there is something on this computer for the user to delete. */
const isDeletable = (details) =>
  !details.bundled && !details.downloading && (details.available || details.size_bytes > 0);

/** The card's state, also its `data-state` (read by the end-to-end suite). */
const cardState = (details, deleting) => {
  if (details.bundled) return details.available ? "bundled" : "bundledMissing";
  if (deleting) return "deleting";
  if (details.downloading) return "downloading";
  if (details.available) return "present";
  return details.size_bytes > 0 ? "incomplete" : "absent";
};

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
  const [checking, setChecking] = useState(false);
  const [deleting, setDeleting] = useState(false);
  // A failed read and a failed deletion are two things: the next successful
  // read clears the first only.
  const [readError, setReadError] = useState(null);
  const [deleteError, setDeleteError] = useState(null);
  const readFailedRef = useRef(false);
  const checkingRef = useRef(false);
  const statusRef = useRef(null);

  // The fresh details, or null when they could not be read (the card then
  // keeps what it showed, and reads again).
  const refresh = useCallback(async () => {
    try {
      // One record per outage, not one per retry.
      const next = await apiClient.get(PATH, { silentFailure: readFailedRef.current });
      readFailedRef.current = false;
      setReadError(null);
      setDetails(next);
      return next;
    } catch (err) {
      if (!readFailedRef.current) {
        readFailedRef.current = true;
        log.error("Embedding model details request failed", failureForLog(err));
      }
      setReadError(requestErrorText(err));
      return null;
    }
  }, []);

  useEffect(() => {
    // refresh sets state only once the request has answered.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    refresh();
  }, [refresh]);

  const polling = Boolean(details?.downloading || readError);
  useEffect(() => {
    if (!polling) return undefined;
    const id = setInterval(refresh, POLL_MS);
    return () => clearInterval(id);
  }, [polling, refresh]);

  // A deletion takes the button away: the focus goes to the card's status,
  // which then announces the result. This effect runs after the closing
  // dialog's own attempt to give the focus back.
  useEffect(() => {
    if (deleting) statusRef.current?.focus();
  }, [deleting]);

  const askToDelete = async () => {
    if (checkingRef.current) return;
    checkingRef.current = true;
    setChecking(true);
    setDeleteError(null);
    // The confirmation speaks of the model and the knowledge bases as they
    // are now; a model already gone needs none.
    const next = await refresh();
    checkingRef.current = false;
    setChecking(false);
    if (next && isDeletable(next)) setConfirming(true);
  };

  const handleDelete = async () => {
    setConfirming(false);
    setDeleting(true);
    try {
      setDetails(await apiClient.delete(PATH, { timeoutMs: DELETE_TIMEOUT_MS }));
    } catch (err) {
      log.info("Embedding model deletion refused or failed", failureForLog(err));
      // Whatever the request says, what is on disk decides what is shown.
      const now = await refresh();
      if (!now || now.available || now.downloading || now.size_bytes > 0) {
        setDeleteError(requestErrorText(err));
      }
    } finally {
      setDeleting(false);
    }
  };

  const size = formatBytes(details?.size_bytes ?? 0);

  const state = details ? cardState(details, deleting) : null;
  const error = deleteError ?? readError;

  const knowledgeBases = details?.knowledge_bases ?? 0;

  return (
    <>
      <SettingsCard
        icon={<Database className="w-5 h-5 text-[var(--fit-good)]" />}
        title={t("settings:embeddingModel.title")}
        description={t("settings:embeddingModel.description")}
        control={
          details && isDeletable(details) ? (
            <button
              type="button"
              data-testid="embedding-model-delete"
              aria-label={t("settings:embeddingModel.deleteLabel")}
              onClick={askToDelete}
              // aria-disabled while reading: a disabled button loses the focus
              // the dialog gives back when it closes.
              aria-disabled={checking}
              disabled={deleting}
              className="text-[13px] rounded-lg border border-[var(--line)] bg-[var(--canvas)] text-[var(--ink)] px-3 py-1.5 hover:border-red-400/60 hover:text-red-300 focus:outline-none focus:border-red-400/60 transition-colors whitespace-nowrap disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {t("common:actions.delete")}
            </button>
          ) : null
        }
      >
        {details && (
          <p
            ref={statusRef}
            role="status"
            tabIndex={-1}
            data-testid="embedding-model-status"
            data-state={state}
            className="text-[13px] text-[var(--ink)]"
          >
            {t(`settings:embeddingModel.${state}`, { size })}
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
        danger
      />
    </>
  );
}
