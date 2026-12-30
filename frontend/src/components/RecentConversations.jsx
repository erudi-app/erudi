import React, { useState } from "react";
import PropTypes from "prop-types";
import { ChevronDown, Download, Folder, RefreshCcw, PenLine, X } from "lucide-react";
import { Link } from "react-router-dom";
import { useTranslation } from "react-i18next";
import ErrorModal from "./modals/ErrorModal";
import { API_BASE_URL } from "../config/api.js";
import { tracedFetch } from "../services/api/client";
import { createLogger } from "../utils/logger";
import { conversationPath } from "../utils/routes";
import { exportConversation } from "../utils/conversationExport";
import { failureForLog, requestErrorText, responseError } from "../utils/apiErrors";
import {
  beginConversationDelete,
  conversationDeleteFailed,
  dropConversation,
} from "../shared/turns/turnStore";
import useTurnStatuses from "../shared/turns/useTurnStatuses";
import useCloseOnEscape from "./modals/useCloseOnEscape";
import ProviderIcon, { PROVIDER_SHAPE } from "./ProviderIcon";
import { leavesComputer } from "../utils/cloudModels";
import { dropDraft } from "../shared/composerDrafts";
import { DEFAULT_CONVERSATION_NAME } from "../utils/conversationNames";
const log = createLogger("RecentConversations");

// Keyboard focus ring shared by the header buttons (same as ModelPicker).
const FOCUS_RING = "focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60";
// What a row's indicator says of its conversation's turn: an answer is being
// prepared or written (a pulsing dot), a message waits its turn (a hollow
// dot), an answer waits for the user's approval on a permission card (an
// amber dot), or one ended out of sight and waits to be seen — ready (a solid
// emerald dot) or failed (a solid red dot), cleared when the conversation is
// opened or the window comes back to it. `badge` is the indicator's kind, as
// the end-to-end suite reads it (`data-badge`).
const ANSWERING = {
  badge: "answering",
  labelKey: "chat:history.badge.answering",
  className: "bg-emerald-400 animate-pulse",
};
const TURN_INDICATORS = {
  waiting: ANSWERING,
  "loading-model": ANSWERING,
  streaming: ANSWERING,
  queued: {
    badge: "waiting",
    labelKey: "chat:history.badge.waiting",
    className: "border border-emerald-400",
  },
  approval: {
    badge: "approval",
    labelKey: "chat:history.badge.approval",
    className: "bg-amber-400",
  },
  "done-unseen": {
    badge: "ready",
    labelKey: "chat:history.badge.ready",
    className: "bg-emerald-400",
  },
  "error-unseen": {
    badge: "failed",
    labelKey: "chat:history.badge.failed",
    className: "bg-red-400",
  },
};

// A row's indicator: the turn store's, which knows best once this session
// has seen the conversation's card (`approvalKnown`); before that (the app
// just opened), the history list's `approval_pending` says a card waits.
function indicatorFor(entry, conversation) {
  const status = entry?.status;
  if (status && status !== "idle") {
    return TURN_INDICATORS[status] ?? null;
  }
  if (!entry?.approvalKnown && conversation?.approval_pending === true) {
    return TURN_INDICATORS.approval;
  }
  return null;
}

// The conversations whose DELETE is on its way (shared by every history list).
const deletesInFlight = new Set();

/**
 * The sidebar's "Recents": the conversations, newest activity first, under a
 * heading that folds them away (and a refresh button). A row is a link to its
 * conversation (Tab reaches it, Enter opens it); on hover or keyboard focus it
 * offers export, rename and delete (each reachable with Tab, pressed with
 * Enter or Space). A row shows
 * its conversation's turn (an answer written, waiting, waiting for an approval,
 * ready or failed out of sight) and, while the first answer's title streams, that title.
 * A conversation that works in a folder (#541) carries an icon and its name;
 * one whose messages go to a cloud provider (#901), the provider's icon.
 *
 * Ownership contract (#228): THIS component issues the single DELETE request;
 * `onDelete` (and `onRename` after the PATCH) only updates what is shown.
 */
export default function RecentConversations({
  items = [],
  selectedId = null,
  onRename = null,
  onDelete = null,
  onRefresh = null,
  loadError = null,
}) {
  const { t } = useTranslation();
  // The per-conversation turn statuses (shared/turns): the "answering"
  // indicator, and the title as it streams.
  const turnStatuses = useTurnStatuses();
  const displayName = (name) =>
    name === DEFAULT_CONVERSATION_NAME ? t("chat:conversation.untitled") : name;
  // The title while it streams fills the default name only: a fetched real
  // name (or a rename) always wins over the session's draft.
  const rowName = (conv) => {
    const draft = turnStatuses.get(String(conv.id))?.titleDraft;
    return conv.name === DEFAULT_CONVERSATION_NAME && draft ? draft : displayName(conv.name);
  };
  const [open, setOpen] = useState(true);
  const [editingId, setEditingId] = useState(null);
  const [tempName, setTempName] = useState("");
  const [loading, setLoading] = useState(false);
  const [showDeleteConfirm, setShowDeleteConfirm] = useState(false);
  useCloseOnEscape(showDeleteConfirm, () => setShowDeleteConfirm(false));
  const [pendingDeleteId, setPendingDeleteId] = useState(null);
  const pendingFolder = items.find((conv) => conv.id === pendingDeleteId)?.folder ?? null;
  const [errorMessage, setErrorMessage] = useState("");

  const renameConversation = async (id, name) => {
    try {
      const res = await tracedFetch(`${API_BASE_URL}/conversations/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name }),
      });

      if (!res.ok) {
        throw await responseError(res);
      }
      onRename?.(id, name);
    } catch (err) {
      log.error("Conversation rename failed", failureForLog(err));
      setErrorMessage(t("chat:history.renameFailed", { error: requestErrorText(err) }));
    } finally {
      setEditingId(null);
    }
  };

  // Ownership contract (#228): THIS child owns the DELETE mutation. It issues the
  // single DELETE request, then calls onDelete for post-delete UI only. Parents'
  // onDelete callbacks must NOT repeat the DELETE (state/navigation only), or the
  // request fires twice ~10ms apart with distinct request ids.
  //
  // The answer the conversation is streaming, if any, is aborted first: the
  // backend deletes a conversation only once its turn has ended, and the abort
  // ends it now rather than at the end of the generation. A second delete of
  // the same conversation while the first is on its way sends nothing.
  const deleteConversation = async (id) => {
    if (deletesInFlight.has(String(id))) return;
    deletesInFlight.add(String(id));
    // The live answer is aborted first (the backend deletes only once the
    // turn has ended); the queued messages hold, and are dropped only once
    // the delete succeeded — a failed delete loses nothing queued.
    beginConversationDelete(id);
    try {
      const res = await tracedFetch(`${API_BASE_URL}/conversations/${id}`, {
        method: "DELETE",
        headers: { "Content-Type": "application/json" },
      });

      if (!res.ok) {
        throw await responseError(res);
      }

      dropConversation(id);
      dropDraft(id);
      onDelete?.(id);
    } catch (err) {
      conversationDeleteFailed(id);
      log.error("Conversation delete failed", failureForLog(err));
      setErrorMessage(t("chat:history.deleteFailed", { error: requestErrorText(err) }));
    } finally {
      deletesInFlight.delete(String(id));
      setEditingId(null);
    }
  };

  // The save dialog and the file belong to the main process; a cancelled dialog
  // is not a failure.
  const exportRow = async (id) => {
    try {
      await exportConversation(id, { t });
    } catch (err) {
      log.error("Conversation export failed", failureForLog(err));
      setErrorMessage(t("chat:export.failed", { error: requestErrorText(err) }));
    }
  };

  // A row action: a button for the mouse and for the keyboard (Tab reaches it,
  // Enter and Space press it), never a click on the row behind it.
  const rowAction = (label, action) => ({
    role: "button",
    tabIndex: 0,
    "aria-label": label,
    onClick: (e) => {
      e.stopPropagation();
      action();
    },
    onKeyDown: (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        e.stopPropagation();
        action();
      }
    },
  });

  const renderItems = () => {
    if (loading) {
      return (
        <div className="flex items-center justify-center py-4">
          <div className="w-5 h-5 border-2 border-gray-400 border-t-emerald-400 rounded-full animate-spin"></div>
        </div>
      );
    }

    if (items.length === 0) {
      return <p className="px-3 py-1 text-sm italic text-gray-500">{t("chat:history.empty")}</p>;
    }

    return items.map((conv) => {
      const isSelected = String(selectedId) === String(conv.id);
      const isEditing = editingId === conv.id;
      const indicator = indicatorFor(turnStatuses.get(String(conv.id)), conv);

      return (
        <div
          key={conv.id}
          data-testid="conversation-row"
          data-conversation-id={conv.id}
          className={`relative group rounded-lg text-sm transition-colors duration-150 ${
            isSelected
              ? "bg-white/10 text-white"
              : "text-gray-300 hover:bg-white/5 hover:text-white"
          }`}
        >
          {isEditing ? (
            <input
              value={tempName}
              placeholder={displayName(conv.name)}
              onChange={(e) => setTempName(e.target.value)}
              onKeyDown={async (e) => {
                if (e.key === "Enter" && tempName.trim()) {
                  await renameConversation(conv.id, tempName.trim());
                  e.stopPropagation();
                }
                if (e.key === "Escape") {
                  e.preventDefault();
                  setEditingId(null);
                }
              }}
              onBlur={() => setEditingId(null)}
              autoFocus
              className="w-full px-3 py-1.5 bg-transparent focus:outline-none focus:ring-0 focus:shadow-none focus:border-transparent border-b border-emerald-400"
            />
          ) : (
            <Link
              to={conversationPath(conv.id)}
              aria-current={isSelected ? "page" : undefined}
              title={conv.folder ? `${rowName(conv)} · ${conv.folder.path}` : rowName(conv)}
              className={`block rounded-lg py-1.5 px-3 ${FOCUS_RING}`}
            >
              <span
                data-testid="conversation-row-name"
                className="block truncate group-hover:pr-16 group-focus-within:pr-16"
              >
                {conv.folder && (
                  <Folder
                    aria-hidden
                    className="mr-1.5 inline h-3.5 w-3.5 align-[-2px] text-gray-500"
                  />
                )}
                {leavesComputer(conv.provider) && (
                  <span
                    data-testid="conversation-row-cloud"
                    title={t("chat:cloud.row", { provider: conv.provider.name })}
                  >
                    <ProviderIcon
                      reach={conv.provider.reach}
                      className="mr-1.5 inline h-3.5 w-3.5 align-[-2px] text-gray-500"
                    />
                    <span className="sr-only">
                      {t("chat:cloud.row", { provider: conv.provider.name })}{" "}
                    </span>
                  </span>
                )}
                {rowName(conv)}
                {conv.folder && (
                  <span data-testid="conversation-row-folder" className="text-xs text-gray-500">
                    {" · "}
                    {conv.folder.name}
                  </span>
                )}
              </span>
            </Link>
          )}

          {/* An answer is being written for this conversation, waits for
              the user's approval, or ended unseen (wherever the user is): a
              small dot, yielding to the action icons on hover or focus. */}
          {indicator && !isEditing && (
            <span
              role="status"
              data-badge={indicator.badge}
              aria-label={t(indicator.labelKey)}
              className={`absolute right-2 top-1/2 -translate-y-1/2 h-2 w-2 rounded-full group-hover:opacity-0 group-focus-within:opacity-0 ${indicator.className}`}
            />
          )}

          <div className="absolute right-2 top-1/2 -translate-y-1/2 flex gap-2 opacity-0 group-hover:opacity-100 group-focus-within:opacity-100">
            <Download
              {...rowAction(t("chat:export.action"), () => exportRow(conv.id))}
              className="w-4 h-4 text-gray-400 hover:text-gray-200 cursor-pointer"
            />
            <PenLine
              {...rowAction(t("chat:history.renameConversation"), () => {
                setEditingId(conv.id);
                setTempName(conv.name === DEFAULT_CONVERSATION_NAME ? "" : conv.name);
              })}
              className="w-4 h-4 text-gray-400 hover:text-gray-200 cursor-pointer"
            />
            <X
              {...rowAction(t("chat:history.deleteConversation"), () => {
                setPendingDeleteId(conv.id);
                setShowDeleteConfirm(true);
              })}
              className="w-4 h-4 text-red-400 hover:text-red-300 cursor-pointer"
            />
          </div>
        </div>
      );
    });
  };

  const closeErrorModal = () => {
    setErrorMessage("");
  };

  const handleRefresh = async (e) => {
    e.stopPropagation();
    setLoading(true);
    try {
      await onRefresh?.();
    } catch (err) {
      log.error("Failed to refresh conversations:", err);
      setErrorMessage(
        t("chat:errors.refreshConversations", {
          error: requestErrorText(err),
        })
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="text-gray-200 h-full flex flex-col min-h-0">
      <div className="group/heading flex items-center justify-between flex-shrink-0 px-3 pt-2 pb-1">
        <button
          type="button"
          data-testid="recents-toggle"
          aria-expanded={open}
          onClick={() => setOpen(!open)}
          className={`flex items-center gap-1 rounded text-xs text-gray-500 hover:text-gray-300 ${FOCUS_RING}`}
        >
          <span>{t("chat:history.recents")}</span>
          <ChevronDown
            aria-hidden="true"
            className={`w-3.5 h-3.5 transition-transform ${open ? "" : "-rotate-90"}`}
          />
        </button>
        <button
          type="button"
          aria-label={t("chat:history.refreshConversations")}
          title={t("chat:history.refreshConversations")}
          className={`rounded p-0.5 text-gray-500 opacity-0 group-hover/heading:opacity-100 focus-visible:opacity-100 hover:text-gray-300 ${FOCUS_RING}`}
          onClick={handleRefresh}
        >
          <RefreshCcw aria-hidden="true" className="w-3.5 h-3.5" />
        </button>
      </div>

      {open && (
        <div data-testid="recents" className="flex-1 min-h-0 overflow-y-auto custom-scroll pb-2">
          {loadError && (
            <p role="alert" className="px-3 py-1 text-xs text-red-300">
              {loadError}
            </p>
          )}
          {renderItems()}
        </div>
      )}

      {showDeleteConfirm && (
        <div
          role="dialog"
          aria-modal={true}
          aria-labelledby="delete-conversation-title"
          className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50"
        >
          <div className="bg-[#272727] text-white rounded-lg p-6 w-full max-w-sm shadow-lg">
            <h2 id="delete-conversation-title" className="text-lg font-semibold mb-4">
              {t("chat:history.deleteConfirmTitle")}
            </h2>
            <p className="text-sm mb-6">
              {t("chat:history.deleteConfirmBody")}
              {pendingFolder && (
                <span data-testid="delete-keeps-folder" className="mt-2 block text-gray-300">
                  {t("chat:folder.keptOnDelete", { name: pendingFolder.name })}
                </span>
              )}
            </p>
            <div className="flex justify-end gap-3">
              <button
                onClick={() => setShowDeleteConfirm(false)}
                className="px-4 py-2 text-sm bg-gray-600 hover:bg-gray-700 rounded"
              >
                {t("common:actions.cancel")}
              </button>
              <button
                onClick={() => {
                  deleteConversation(pendingDeleteId);
                  setShowDeleteConfirm(false);
                }}
                className="px-4 py-2 text-sm bg-red-600 hover:bg-red-700 rounded"
              >
                {t("common:actions.delete")}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Error Popup */}
      <ErrorModal errorMessage={errorMessage} onClose={closeErrorModal} />
    </div>
  );
}

RecentConversations.propTypes = {
  items: PropTypes.arrayOf(
    PropTypes.shape({
      id: PropTypes.oneOfType([PropTypes.string, PropTypes.number]).isRequired,
      name: PropTypes.string,
      approval_pending: PropTypes.bool,
      folder: PropTypes.shape({ name: PropTypes.string, path: PropTypes.string }),
      provider: PROVIDER_SHAPE,
    })
  ),
  selectedId: PropTypes.oneOfType([PropTypes.string, PropTypes.number]),
  onRename: PropTypes.func,
  onDelete: PropTypes.func,
  onRefresh: PropTypes.func,
  loadError: PropTypes.string,
};
