import React, { useEffect, useId, useRef, useState } from "react";
import PropTypes from "prop-types";
import { Folder, Search } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { useTranslation } from "react-i18next";
import apiClient from "../services/api/client";
import useCloseOnEscape from "./modals/useCloseOnEscape";
import { useConversationList } from "../shared/conversationList";
import { conversationPath } from "../utils/routes";
import { DEFAULT_CONVERSATION_NAME } from "../utils/conversationNames";
import { formatRelativeDay } from "../i18n/format";
import { highlightParts } from "../utils/highlight";
import { createLogger } from "../utils/logger";

const log = createLogger("SearchPalette");

// How long the field waits for a pause in the typing before it asks the
// backend (#429).
export const SEARCH_DEBOUNCE_MS = 200;
// What the palette lists: the most recent conversations while nothing is
// typed, and at most this many matches.
export const RECENT_COUNT = 8;
export const RESULT_LIMIT = 20;

/**
 * The search palette (⌘K / Ctrl+K, and the sidebar's Search): a field over
 * the conversations' titles and message text (`GET /conversations/search`).
 * Each result is a conversation: its title in bold, below it the excerpt
 * where the words appear (highlighted), its last activity on the right. With
 * nothing typed it lists the most recent conversations (or says they are
 * being read). ↑ ↓ move, Enter opens, Escape (or a click outside) closes; Tab
 * keeps the focus in its field.
 */
export default function SearchPalette({ isOpen, onClose }) {
  if (!isOpen) return null;
  return <OpenPalette onClose={onClose} />;
}

function OpenPalette({ onClose }) {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const baseId = useId();
  const listId = `${baseId}-list`;
  const optionId = (index) => `${baseId}-option-${index}`;
  const inputRef = useRef(null);
  const listRef = useRef(null);
  const { items: recent, loaded } = useConversationList();
  const [query, setQuery] = useState("");
  // What the backend answered for the text it was asked about —
  // `{ text, rows }` or `{ text, failed }` — counted only while that text is
  // still what is typed.
  const [outcome, setOutcome] = useState(null);
  const [active, setActive] = useState(0);
  useCloseOnEscape(true, onClose);

  const typed = query.trim();
  const current = outcome && outcome.text === typed ? outcome : null;
  // While a newer answer is on its way, the previous results stay on screen.
  const [shownRows, setShownRows] = useState(null);
  if (current?.rows && shownRows !== current.rows) setShownRows(current.rows);
  if (!typed && shownRows !== null) setShownRows(null);
  const searching = Boolean(typed);
  const rows = searching ? (shownRows ?? []) : recent.slice(0, RECENT_COUNT);
  const failed = searching && Boolean(current?.failed);
  const activeIndex = Math.max(0, Math.min(active, rows.length - 1));

  // The focus goes to the field on open, and back where it was on close.
  useEffect(() => {
    const before = document.activeElement;
    inputRef.current?.focus();
    return () => {
      if (before && typeof before.focus === "function" && document.contains(before)) {
        before.focus();
      }
    };
  }, []);

  useEffect(() => {
    if (!typed) return undefined;
    // A newer query (or a close) retires this one, so a slow answer never
    // overwrites the results of what is typed now.
    let live = true;
    const timer = setTimeout(async () => {
      try {
        const found = await apiClient.get(
          `/conversations/search?q=${encodeURIComponent(typed)}&limit=${RESULT_LIMIT}`
        );
        if (live) setOutcome({ text: typed, rows: Array.isArray(found) ? found : [] });
      } catch (err) {
        if (live) {
          log.error("Conversation search failed", err);
          setOutcome({ text: typed, failed: true });
        }
      }
    }, SEARCH_DEBOUNCE_MS);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [typed]);

  // The active result stays in view as the arrows move it.
  useEffect(() => {
    listRef.current
      ?.querySelector(`[data-index="${activeIndex}"]`)
      ?.scrollIntoView?.({ block: "nearest" });
  }, [activeIndex]);

  const open = (row) => {
    onClose();
    navigate(conversationPath(row.id));
  };

  const onKeyDown = (event) => {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      setActive(Math.min(activeIndex + 1, rows.length - 1));
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      setActive(Math.max(activeIndex - 1, 0));
    } else if (event.key === "Enter" && !event.nativeEvent?.isComposing) {
      event.preventDefault();
      if (rows[activeIndex]) open(rows[activeIndex]);
    }
  };

  const title = (row) =>
    row.name === DEFAULT_CONVERSATION_NAME ? t("chat:conversation.untitled") : row.name;

  const highlighted = (text) =>
    highlightParts(text, typed).map((part, index) =>
      part.match ? (
        <mark key={index} className="bg-transparent text-emerald-400 font-semibold">
          {part.text}
        </mark>
      ) : (
        <React.Fragment key={index}>{part.text}</React.Fragment>
      )
    );

  let status = null;
  if (failed) status = t("chat:search.failed");
  else if (searching && current?.rows && rows.length === 0) status = t("chat:search.noResults");
  else if (!searching && !loaded) status = t("chat:search.loading");
  else if (!searching && rows.length === 0) status = t("chat:search.empty");

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/60 px-4 pt-[14vh]"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div
        data-testid="search-palette"
        // The focus stays in the palette: its field is the one place to type,
        // and what is behind it is inert (AppLayout).
        onKeyDown={(event) => {
          if (event.key === "Tab") {
            event.preventDefault();
            inputRef.current?.focus();
          }
        }}
        role="dialog"
        aria-modal="true"
        aria-label={t("chat:search.label")}
        className={[
          "w-full max-w-2xl overflow-hidden rounded-2xl",
          "border border-white/10 bg-[rgba(22,40,36,0.92)] backdrop-blur-[18px] saturate-[1.4]",
          "shadow-[0_8px_30px_-4px_rgba(0,0,0,0.45),inset_0_1px_0_rgba(255,255,255,0.06)]",
        ].join(" ")}
      >
        <div className="flex items-center gap-3 border-b border-white/10 px-5 py-4 transition-colors focus-within:border-emerald-400">
          <Search aria-hidden className="w-5 h-5 shrink-0 text-emerald-400" />
          <input
            ref={inputRef}
            data-testid="search-palette-input"
            type="text"
            role="combobox"
            aria-expanded={rows.length > 0}
            aria-controls={listId}
            aria-autocomplete="list"
            aria-activedescendant={rows.length > 0 ? optionId(activeIndex) : undefined}
            aria-label={t("chat:search.label")}
            placeholder={t("chat:search.placeholder")}
            value={query}
            maxLength={200}
            onChange={(event) => {
              setQuery(event.target.value);
              setActive(0);
            }}
            onKeyDown={onKeyDown}
            className="flex-1 border-0 bg-transparent text-base text-gray-100 placeholder-gray-400 focus:outline-none focus:ring-0"
          />
        </div>

        <ul
          ref={listRef}
          id={listId}
          role="listbox"
          aria-label={t("chat:search.resultsLabel")}
          className="max-h-[50vh] overflow-y-auto custom-scroll p-2"
        >
          {rows.map((row, index) => (
            <li
              key={row.id}
              id={optionId(index)}
              role="option"
              aria-selected={index === activeIndex}
              data-index={index}
              data-testid="search-result"
              data-conversation-id={row.id}
              onMouseMove={() => setActive(index)}
              onClick={() => open(row)}
              className={`flex cursor-pointer items-start gap-4 rounded-xl px-4 py-3 ${
                index === activeIndex ? "bg-white/10" : ""
              }`}
            >
              <div className="min-w-0 flex-1">
                <p
                  data-testid="search-result-title"
                  className="truncate text-sm font-semibold text-white"
                >
                  {row.folder && (
                    <Folder
                      aria-hidden
                      className="mr-1.5 inline h-3.5 w-3.5 align-[-2px] text-gray-400"
                    />
                  )}
                  {highlighted(title(row))}
                  {row.folder && (
                    <span
                      data-testid="search-result-folder"
                      title={row.folder.path}
                      className="text-xs font-normal text-gray-400"
                    >
                      {" · "}
                      {row.folder.name}
                    </span>
                  )}
                </p>
                {searching && row.excerpt && (
                  <p
                    data-testid="search-result-excerpt"
                    className="mt-1 line-clamp-2 text-sm text-gray-300"
                  >
                    {highlighted(row.excerpt)}
                  </p>
                )}
              </div>
              <span
                data-testid="search-result-date"
                className="shrink-0 pt-0.5 text-xs text-gray-400"
              >
                {formatRelativeDay(row.last_message_time)}
              </span>
            </li>
          ))}
        </ul>
        {status && (
          <p
            role={failed ? "alert" : "status"}
            className={`px-6 pb-4 text-sm ${failed ? "text-red-300" : "text-gray-400"}`}
          >
            {status}
          </p>
        )}

        <p className="border-t border-white/10 px-5 py-2.5 text-xs text-gray-400">
          {t("chat:search.hint")}
        </p>
      </div>
    </div>
  );
}

SearchPalette.propTypes = {
  isOpen: PropTypes.bool.isRequired,
  onClose: PropTypes.func.isRequired,
};

OpenPalette.propTypes = {
  onClose: PropTypes.func.isRequired,
};
