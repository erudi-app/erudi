import React, { useCallback, useEffect, useRef, useState } from "react";
import PropTypes from "prop-types";
import { ChevronLeft, ChevronRight, Pencil, Search } from "lucide-react";
import { useTranslation } from "react-i18next";
import apiClient from "../../services/api/client";
import { formatRelativeDay } from "../../i18n/format";
import useDebouncedValue from "../../shared/hooks/useDebouncedValue";
import { draftOf } from "../../utils/memoryDrafts";
import { memoriesPath } from "../../utils/memoryPaths";
import MemoryEditor from "./MemoryEditor";

const SEARCH_DELAY_MS = 250;

/**
 * The memories of one folder, a page at a time, the last changed first: the
 * global memory, or a conversation's notes (`conversationId`). A row or its
 * pencil opens the editor under it. The files are the store, so the list is
 * read again when the window comes back, unless an edit is under way.
 *
 * An edit not saved is never dropped by another gesture: opening another
 * memory, a page or a search waits for Save or Cancel, and says so. One left
 * open when the page or the window went away is open again when it is back,
 * above the list when its row is on another page.
 * `onDirty(dirty)` lets the window that holds the list wait too, with its own
 * `blocked` count: each change of it says the same thing. `actions` stand at
 * the end of the last line. `refreshKey` changes when something outside the
 * list changed the files; `onEverything(count)` hears how many memories the
 * folder holds, whatever the search. Its words reach no log (`data-private`).
 */
export default function MemoryList({
  conversationId = null,
  searchable = false,
  refreshKey = 0,
  blocked = 0,
  onDirty,
  onEverything,
  actions = null,
}) {
  const { t } = useTranslation();
  const [state, setState] = useState(null);
  const [failed, setFailed] = useState(false);
  const [page, setPage] = useState(1);
  const [typed, setTyped] = useState("");
  const search = useDebouncedValue(typed.trim(), SEARCH_DELAY_MS);
  const [openId, setOpenId] = useState(() => draftOf(conversationId)?.id ?? null);
  const [waiting, setWaiting] = useState(false);
  const dirtyRef = useRef(false);
  const requestRef = useRef(0);

  const load = useCallback(() => {
    const request = ++requestRef.current;
    apiClient.get(memoriesPath({ conversationId, page, search })).then(
      (body) => {
        if (request !== requestRef.current) return;
        setState(body);
        setFailed(false);
        onEverything?.(body.everything ?? 0);
      },
      () => {
        // The API client recorded the failure; the list says it.
        if (request === requestRef.current) setFailed(true);
      }
    );
  }, [conversationId, page, search, onEverything]);

  useEffect(() => {
    load();
    return () => {
      requestRef.current += 1;
    };
  }, [load, refreshKey]);

  useEffect(() => {
    const readAgain = () => {
      if (!dirtyRef.current) load();
    };
    window.addEventListener("focus", readAgain);
    return () => window.removeEventListener("focus", readAgain);
  }, [load]);

  const hearDirty = useCallback(
    (dirty) => {
      dirtyRef.current = dirty;
      if (!dirty) setWaiting(false);
      onDirty?.(dirty);
    },
    [onDirty]
  );
  // What another gesture does first: nothing while an edit is not saved.
  const unlessEditing = (gesture) => {
    if (dirtyRef.current) setWaiting(true);
    else gesture();
  };

  const items = state?.items ?? [];
  const total = state?.total ?? 0;
  const pages = Math.max(1, Math.ceil(total / (state?.page_size ?? 1)));
  const current = state?.page ?? 1;
  const close = () => {
    setOpenId(null);
    load();
  };

  const editor = openId !== null && (
    <MemoryEditor
      key={openId}
      id={openId}
      conversationId={conversationId}
      notice={waiting || blocked > 0 ? t("memory:editor.saveFirst") : null}
      onDirty={hearDirty}
      onSaved={close}
      onForgotten={close}
      onCancel={() => setOpenId(null)}
    />
  );
  const elsewhere = !items.some((memory) => memory.id === openId);

  return (
    <div className="flex flex-col gap-3" data-testid="memory-list" data-private="">
      {searchable && (
        <div className="relative">
          <Search
            className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--ink-faint)]"
            aria-hidden
          />
          <input
            type="search"
            data-testid="memory-search"
            aria-label={t("memory:list.search")}
            placeholder={t("memory:list.search")}
            maxLength={200}
            value={typed}
            onChange={(e) => {
              const text = e.target.value;
              unlessEditing(() => {
                setTyped(text);
                setPage(1);
                setOpenId(null);
              });
            }}
            className="w-full rounded-xl border border-[var(--line-strong)] bg-[var(--canvas)] py-2 pl-9 pr-3 text-[13px] text-[var(--ink)] placeholder-[var(--ink-faint)] focus:border-[var(--fit-good)] focus:outline-none"
          />
        </div>
      )}
      {failed && (
        <p role="alert" className="text-[12px] text-red-300/90">
          {t("memory:list.failed")}
        </p>
      )}
      {state && total === 0 && (
        <p data-testid="memory-empty" className="py-2 text-[13px] text-[var(--ink-dim)]">
          {t(
            search
              ? "memory:list.notFound"
              : conversationId === null
                ? "memory:list.empty"
                : "memory:list.emptyNotes"
          )}
        </p>
      )}
      {state && elsewhere && editor && (
        <div className="overflow-hidden rounded-xl border border-[var(--line)]">{editor}</div>
      )}
      {items.length > 0 && (
        <ul className="overflow-hidden rounded-xl border border-[var(--line)]">
          {items.map((memory) => (
            <li key={memory.id} className="border-b border-[var(--line)] last:border-b-0">
              <button
                type="button"
                data-testid="memory-row"
                data-memory-id={memory.id}
                aria-expanded={openId === memory.id}
                onClick={() =>
                  unlessEditing(() => setOpenId(openId === memory.id ? null : memory.id))
                }
                className="flex w-full items-center justify-between gap-4 px-4 py-3 text-left transition-colors hover:bg-white/5"
              >
                <span className="min-w-0 truncate text-[14px] text-[var(--ink)]">
                  {memory.title}
                </span>
                <span className="flex shrink-0 items-center gap-3 text-[12px] text-[var(--ink-faint)]">
                  {formatRelativeDay(memory.updated_at)}
                  <Pencil className="h-3.5 w-3.5" aria-label={t("memory:list.edit")} />
                </span>
              </button>
              {openId === memory.id && editor}
            </li>
          ))}
        </ul>
      )}
      {state && (total > 0 || actions) && (
        <div className="flex flex-wrap items-center justify-between gap-2 text-[12px] text-[var(--ink-faint)]">
          <span className="flex items-center gap-2">
            <span data-testid="memory-total">
              {total > 0 &&
                t(conversationId === null ? "memory:list.total" : "memory:list.totalNotes", {
                  count: total,
                })}
            </span>
            {pages > 1 && (
              <span className="flex items-center gap-1">
                <button
                  type="button"
                  data-testid="memory-previous"
                  aria-label={t("memory:list.previous")}
                  disabled={current <= 1}
                  onClick={() => unlessEditing(() => setPage(current - 1))}
                  className="rounded p-0.5 hover:text-[var(--ink)] disabled:opacity-30"
                >
                  <ChevronLeft className="h-4 w-4" aria-hidden />
                </button>
                {t("memory:list.page", { page: current, pages })}
                <button
                  type="button"
                  data-testid="memory-next"
                  aria-label={t("memory:list.next")}
                  disabled={current >= pages}
                  onClick={() => unlessEditing(() => setPage(current + 1))}
                  className="rounded p-0.5 hover:text-[var(--ink)] disabled:opacity-30"
                >
                  <ChevronRight className="h-4 w-4" aria-hidden />
                </button>
              </span>
            )}
          </span>
          {actions}
        </div>
      )}
    </div>
  );
}

MemoryList.propTypes = {
  conversationId: PropTypes.oneOfType([PropTypes.string, PropTypes.number]),
  searchable: PropTypes.bool,
  refreshKey: PropTypes.number,
  blocked: PropTypes.number,
  onDirty: PropTypes.func,
  onEverything: PropTypes.func,
  actions: PropTypes.node,
};
