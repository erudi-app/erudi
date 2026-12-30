import React, { useEffect, useId, useState } from "react";
import PropTypes from "prop-types";
import { Trash2 } from "lucide-react";
import { useTranslation } from "react-i18next";
import apiClient from "../../services/api/client";
import { formatDate } from "../../i18n/format";
import { memoryErrorText, memoryPath } from "../../utils/memories";

const fieldClass =
  "w-full rounded-lg border border-[var(--line-strong)] bg-[var(--canvas)] px-3 py-2 text-[13px] text-[var(--ink)] focus:border-[var(--fit-good)] focus:outline-none";
const quietButton =
  "rounded-lg px-2.5 py-1.5 text-[13px] text-[var(--ink-dim)] hover:text-[var(--ink)] transition-colors disabled:cursor-not-allowed disabled:opacity-50";

/**
 * One memory, opened under its row: its title, its detail, Forget, Cancel and
 * Save. What is saved is the edit of the version that was read: a file saved
 * elsewhere meanwhile (the user's own editor, the agent) is not written over.
 * Both versions are then on screen, and the user takes the file's or keeps
 * theirs. `onDirty(true)` while an edit is not saved.
 */
export default function MemoryEditor({
  id,
  conversationId = null,
  notice = null,
  onDirty,
  onSaved,
  onForgotten,
  onCancel,
}) {
  const { t } = useTranslation();
  const titleId = useId();
  const detailId = useId();
  const path = memoryPath(id, conversationId);
  // The version read last, the texts being edited, and the file's version when
  // it changed meanwhile.
  const [read, setRead] = useState(null);
  const [title, setTitle] = useState("");
  const [detail, setDetail] = useState("");
  const [theirs, setTheirs] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  const take = (memory) => {
    setRead(memory);
    setTitle(memory.title);
    setDetail(memory.detail);
    setTheirs(null);
    setError(null);
  };

  useEffect(() => {
    let live = true;
    apiClient.get(path).then(
      (memory) => {
        if (live) take(memory);
      },
      (err) => {
        // The API client recorded the failure; the editor says it.
        if (live) setError(memoryErrorText(err));
      }
    );
    return () => {
      live = false;
    };
  }, [path]);

  const dirty = read !== null && (title !== read.title || detail !== read.detail);
  useEffect(() => {
    onDirty(dirty);
    return () => onDirty(false);
  }, [dirty, onDirty]);

  const run = async (work) => {
    setBusy(true);
    setError(null);
    try {
      await work();
    } catch (err) {
      // The API client recorded the failure; the editor says it, and what was
      // typed stays.
      setError(memoryErrorText(err));
    } finally {
      setBusy(false);
    }
  };

  const save = (revision) =>
    run(async () => {
      try {
        onSaved(await apiClient.put(path, { title, detail, revision }));
      } catch (err) {
        if (err.detail?.reason !== "changed") throw err;
        const now = await apiClient.get(path);
        // Our own save, sent again after an answer that never came.
        if (now.title === title.trim() && now.detail === detail) onSaved(now);
        else setTheirs(now);
      }
    });

  const forget = () =>
    run(async () => {
      await apiClient.delete(path);
      onForgotten();
    });

  return (
    <div
      data-testid="memory-editor"
      className="flex flex-col gap-3 border-b border-[var(--line)] bg-white/[0.04] px-4 py-4 last:border-b-0"
    >
      {read && (
        <>
          <div className="flex flex-col gap-1.5">
            <label htmlFor={titleId} className="text-[12px] text-[var(--ink-faint)]">
              {t("memory:editor.title")}
            </label>
            <input
              id={titleId}
              data-testid="memory-title"
              type="text"
              maxLength={200}
              value={title}
              autoFocus
              disabled={busy}
              onChange={(e) => setTitle(e.target.value)}
              className={fieldClass}
            />
          </div>
          <div className="flex flex-col gap-1.5">
            <label htmlFor={detailId} className="text-[12px] text-[var(--ink-faint)]">
              {t("memory:editor.detail")}
            </label>
            <textarea
              id={detailId}
              data-testid="memory-detail"
              rows={4}
              value={detail}
              disabled={busy}
              onChange={(e) => setDetail(e.target.value)}
              className={`${fieldClass} custom-scroll max-h-80 resize-y`}
            />
          </div>
        </>
      )}
      {theirs && (
        <div
          data-testid="memory-changed"
          role="alert"
          className="flex flex-col gap-2 rounded-lg border border-amber-400/30 bg-amber-400/5 p-3"
        >
          <p className="text-[12.5px] text-amber-100">{t("memory:editor.changed")}</p>
          <pre className="custom-scroll max-h-40 overflow-y-auto whitespace-pre-wrap break-words text-[12.5px] text-[var(--ink-dim)]">
            {`${theirs.title}\n${theirs.detail}`}
          </pre>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              data-testid="memory-take-theirs"
              disabled={busy}
              onClick={() => take(theirs)}
              className={quietButton}
            >
              {t("memory:editor.takeTheirs")}
            </button>
            <button
              type="button"
              data-testid="memory-keep-mine"
              disabled={busy}
              onClick={() => save(theirs.revision)}
              className={quietButton}
            >
              {t("memory:editor.keepMine")}
            </button>
          </div>
        </div>
      )}
      {(error || notice) && (
        <p role="alert" className="text-[12px] text-red-300/90">
          {error ?? notice}
        </p>
      )}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-[12px] text-[var(--ink-faint)]">
          {read && t("memory:editor.changedOn", { date: formatDate(read.updated_at) })}
        </span>
        <span className="flex items-center gap-1">
          <button
            type="button"
            data-testid="memory-forget"
            title={t("memory:editor.forgetHint")}
            disabled={busy}
            onClick={forget}
            className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[13px] text-red-300/90 transition-colors hover:text-red-200 disabled:opacity-50"
          >
            <Trash2 className="h-3.5 w-3.5" aria-hidden />
            {t("memory:editor.forget")}
          </button>
          <button
            type="button"
            data-testid="memory-cancel"
            disabled={busy}
            onClick={onCancel}
            className={quietButton}
          >
            {t("common:actions.cancel")}
          </button>
          <button
            type="button"
            data-testid="memory-save"
            disabled={busy || !dirty || theirs !== null || title.trim() === ""}
            onClick={() => save(read.revision)}
            className="rounded-lg bg-emerald-400 px-3.5 py-1.5 text-[13px] font-semibold text-[#0b2a22] transition-colors hover:bg-emerald-300 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {t("memory:editor.save")}
          </button>
        </span>
      </div>
    </div>
  );
}

MemoryEditor.propTypes = {
  id: PropTypes.string.isRequired,
  conversationId: PropTypes.oneOfType([PropTypes.string, PropTypes.number]),
  // Why another gesture waits for this edit.
  notice: PropTypes.string,
  onDirty: PropTypes.func.isRequired,
  onSaved: PropTypes.func.isRequired,
  onForgotten: PropTypes.func.isRequired,
  onCancel: PropTypes.func.isRequired,
};
