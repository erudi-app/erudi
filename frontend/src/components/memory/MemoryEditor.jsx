import React, { useEffect, useId, useState } from "react";
import PropTypes from "prop-types";
import { FolderOpen, Trash2 } from "lucide-react";
import { useTranslation } from "react-i18next";
import apiClient from "../../services/api/client";
import { formatDate } from "../../i18n/format";
import { draftOf, keepDraft } from "../../utils/memoryDrafts";
import { editProblem, memoryErrorText } from "../../utils/memories";
import { memoryPath } from "../../utils/memoryPaths";

const fieldClass =
  "w-full rounded-lg border border-[var(--line-strong)] bg-[var(--canvas)] px-3 py-2 text-[13px] text-[var(--ink)] focus:border-[var(--fit-good)] focus:outline-none";
const quietButton =
  "rounded-lg px-2.5 py-1.5 text-[13px] text-[var(--ink-dim)] hover:text-[var(--ink)] transition-colors disabled:cursor-not-allowed disabled:opacity-50";

/**
 * One memory, opened under its row: its title, its detail, Forget, Cancel and
 * Save. What is saved is the edit of the version that was read: a file saved
 * elsewhere meanwhile (the user's own editor, the agent) is not written over.
 * Both versions are then on screen, and the user takes the file's or keeps
 * theirs. A file the app could not write back as it is (`editable` false) is
 * only shown. `onDirty(true)` while an edit is not saved; the edit itself is
 * kept (utils/memoryDrafts.js) and found again if the editor goes away.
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
  const [restored] = useState(() => {
    const draft = draftOf(conversationId);
    return draft?.id === id ? draft : null;
  });
  const [read, setRead] = useState(restored?.read ?? null);
  const [title, setTitle] = useState(restored?.title ?? "");
  const [detail, setDetail] = useState(restored?.detail ?? "");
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
    if (restored) return undefined;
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
  }, [path, restored]);

  const dirty = read !== null && (title !== read.title || detail !== read.detail);
  useEffect(() => {
    onDirty(dirty);
    return () => onDirty(false);
  }, [dirty, onDirty]);
  useEffect(() => {
    if (read) keepDraft(conversationId, dirty ? { id, read, title, detail } : null);
  }, [conversationId, id, read, title, detail, dirty]);
  const problem = dirty ? editProblem({ title, detail }, read) : null;
  const end = (then) => {
    keepDraft(conversationId, null);
    then();
  };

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
        await apiClient.put(path, { title, detail, revision });
        end(onSaved);
      } catch (err) {
        if (err.detail?.reason !== "changed") throw err;
        const now = await apiClient.get(path);
        // Our own save, sent again after an answer that never came.
        if (now.title === title.trim() && now.detail === detail) end(onSaved);
        else setTheirs(now);
      }
    });

  const openFolder = async () => {
    if (!(await window.memoryAPI?.openFolder(conversationId))) {
      setError(t("memory:card.folderFailed"));
    }
  };

  const forget = () =>
    run(async () => {
      try {
        await apiClient.delete(path);
      } catch (err) {
        // Gone already: what the user asked for.
        if (err.status !== 404) throw err;
      }
      end(onForgotten);
    });

  return (
    <div
      data-testid="memory-editor"
      className="flex flex-col gap-3 border-b border-[var(--line)] bg-white/[0.04] px-4 py-4 last:border-b-0"
    >
      {read?.editable === false && (
        <div data-testid="memory-read-only" className="flex flex-col items-start gap-2">
          <p className="text-[12.5px] text-[var(--ink-dim)]">{t("memory:editor.readOnly")}</p>
          {read.detail && (
            <pre className="custom-scroll max-h-60 w-full overflow-y-auto whitespace-pre-wrap break-words text-[12.5px] text-[var(--ink)]">
              {read.detail}
            </pre>
          )}
          <button
            type="button"
            data-testid="memory-read-only-folder"
            onClick={openFolder}
            className="flex items-center gap-1.5 text-[13px] text-[var(--ink-dim)] hover:text-[var(--ink)]"
          >
            <FolderOpen className="h-4 w-4" aria-hidden />
            {t("memory:card.openFolder")}
          </button>
        </div>
      )}
      {read?.editable && (
        <>
          <div className="flex flex-col gap-1.5">
            <label htmlFor={titleId} className="text-[12px] text-[var(--ink-faint)]">
              {t("memory:editor.title")}
            </label>
            <input
              id={titleId}
              data-testid="memory-title"
              type="text"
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
      {(error || problem || notice) && (
        <p role="alert" className="text-[12px] text-red-300/90">
          {error ?? problem ?? notice}
        </p>
      )}
      {restored && dirty && (
        <p className="text-[12px] text-amber-100">{t("memory:editor.restored")}</p>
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
            onClick={() => end(onCancel)}
            className={quietButton}
          >
            {t(read?.editable === false ? "common:actions.close" : "common:actions.cancel")}
          </button>
          {read?.editable !== false && (
            <button
              type="button"
              data-testid="memory-save"
              disabled={
                busy || !dirty || problem !== null || theirs !== null || title.trim() === ""
              }
              onClick={() => save(read.revision)}
              className="rounded-lg bg-emerald-400 px-3.5 py-1.5 text-[13px] font-semibold text-[#0b2a22] transition-colors hover:bg-emerald-300 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {t("memory:editor.save")}
            </button>
          )}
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
