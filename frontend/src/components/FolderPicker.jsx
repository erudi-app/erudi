import React, { useEffect, useRef, useState } from "react";
import PropTypes from "prop-types";
import { Check, ChevronDown, Folder, FolderOpen, MessageCircle } from "lucide-react";
import { useTranslation } from "react-i18next";
import apiClient from "../services/api/client";
import useCloseOnEscape from "./modals/useCloseOnEscape";
import { folderRefusalText } from "../utils/folders";
import { createLogger } from "../utils/logger";

const log = createLogger("FolderPicker");
const ITEM =
  "flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60 hover:bg-white/10";

/**
 * Where a new conversation works (#541), under the home page's composer: free
 * (without access to the user's files), in one of the recent folders, or in
 * one the user picks in the system's own dialog. The backend checks a picked
 * folder (`POST /conversations/folders/check`) and says why it refuses one;
 * it checks again when the conversation is created. `value` is the folder
 * (`{path, name, parent}`) or null; `onChange` gets the new one.
 */
export default function FolderPicker({ value = null, onChange }) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const [recent, setRecent] = useState([]);
  const [refusal, setRefusal] = useState("");
  const [picking, setPicking] = useState(false);
  const rootRef = useRef(null);
  const triggerRef = useRef(null);
  const menuRef = useRef(null);

  const close = (focus = true) => {
    setOpen(false);
    if (focus) triggerRef.current?.focus();
  };
  useCloseOnEscape(open, () => close());

  useEffect(() => {
    if (!open) return undefined;
    let shown = true;
    menuRef.current?.querySelector("button")?.focus();
    apiClient
      .get("/conversations/folders/recent")
      .then((folders) => shown && Array.isArray(folders) && setRecent(folders))
      .catch((err) => log.error("Failed to read the recent folders", err));
    const outside = (event) => {
      if (!rootRef.current?.contains(event.target)) setOpen(false);
    };
    document.addEventListener("mousedown", outside);
    return () => {
      shown = false;
      document.removeEventListener("mousedown", outside);
    };
  }, [open]);

  const choose = (folder) => {
    setRefusal("");
    onChange(folder);
    close();
  };

  const pick = async () => {
    setPicking(true);
    setRefusal("");
    try {
      const path = await window.electron?.openDirectory?.();
      if (!path) return;
      choose(await apiClient.post("/conversations/folders/check", { path }));
    } catch (err) {
      log.warn("The picked folder cannot be used", err);
      setRefusal(folderRefusalText(err));
    } finally {
      setPicking(false);
    }
  };

  // ↑ ↓ move between the entries, as in the other menus.
  const onKeyDown = (event) => {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    event.preventDefault();
    const items = [...menuRef.current.querySelectorAll("button")];
    const step = event.key === "ArrowDown" ? 1 : -1;
    const at = items.indexOf(document.activeElement);
    items[(at + step + items.length) % items.length]?.focus();
  };

  // The chosen folder is listed even when no conversation used it yet.
  const listed =
    value && !recent.some((folder) => folder.path === value.path) ? [value, ...recent] : recent;

  return (
    <div ref={rootRef} className="relative">
      <button
        ref={triggerRef}
        type="button"
        data-testid="folder-picker"
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={value ? t("chat:folder.workIn", { name: value.name }) : t("chat:folder.where")}
        title={value?.path}
        onClick={() => (open ? close() : setOpen(true))}
        className="inline-flex max-w-[220px] items-center gap-1.5 rounded-lg border border-[var(--line-strong)] px-2.5 py-1 text-sm text-[var(--ink)] hover:bg-white/10 focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60"
      >
        {value ? (
          <Folder aria-hidden className="h-[15px] w-[15px] shrink-0" />
        ) : (
          <MessageCircle aria-hidden className="h-[15px] w-[15px] shrink-0" />
        )}
        <span className="truncate">{value ? value.name : t("chat:folder.free")}</span>
        <ChevronDown aria-hidden className="h-3.5 w-3.5 shrink-0 text-gray-400" />
      </button>

      {open && (
        <div
          ref={menuRef}
          role="menu"
          aria-label={t("chat:folder.where")}
          data-testid="folder-menu"
          onKeyDown={onKeyDown}
          className="absolute left-0 top-full z-40 mt-2 w-[340px] max-w-[85vw] rounded-xl border border-white/10 bg-[rgba(14,28,25,0.97)] p-1.5 text-sm shadow-lg"
        >
          <button
            type="button"
            role="menuitemradio"
            aria-checked={!value}
            data-testid="folder-free"
            onClick={() => choose(null)}
            className={`${ITEM} !items-start ${value ? "text-gray-100" : "bg-white/10 text-emerald-200"}`}
          >
            <MessageCircle aria-hidden className="mt-0.5 h-[15px] w-[15px] shrink-0" />
            <span className="min-w-0 flex-1">
              <span className="block">{t("chat:folder.free")}</span>
              <span className="block text-[12px] text-[var(--ink-faint)]">
                {t("chat:folder.freeHint")}
              </span>
            </span>
            {!value && <Check aria-hidden className="mt-0.5 h-3.5 w-3.5 shrink-0" />}
          </button>
          <div className="mx-2 my-1.5 h-px bg-white/10" />
          <div className="eyebrow px-3 pb-1 pt-1 !text-[10px] text-[var(--ink-faint)]">
            {t("chat:folder.inAFolder")}
          </div>
          <div className="custom-scroll max-h-56 overflow-y-auto">
            {listed.map((folder) => {
              const current = folder.path === value?.path;
              return (
                <button
                  key={folder.path}
                  type="button"
                  role="menuitemradio"
                  aria-checked={current}
                  data-testid="folder-recent"
                  title={folder.path}
                  onClick={() => choose(folder)}
                  className={`${ITEM} ${current ? "bg-white/10 text-emerald-200" : "text-gray-100"}`}
                >
                  <Folder aria-hidden className="h-[15px] w-[15px] shrink-0" />
                  <span className="min-w-0 flex-1 truncate">
                    {folder.name}{" "}
                    <span className="mono text-[11px] text-[var(--ink-faint)]">
                      {folder.parent}
                    </span>
                  </span>
                  {current && <Check aria-hidden className="h-3.5 w-3.5 shrink-0" />}
                </button>
              );
            })}
          </div>
          <button
            type="button"
            role="menuitem"
            data-testid="folder-choose"
            disabled={picking}
            onClick={pick}
            className={`${ITEM} text-[var(--ink-dim)] disabled:opacity-60`}
          >
            <FolderOpen aria-hidden className="h-[15px] w-[15px] shrink-0" />
            {t("chat:folder.choose")}
          </button>
          {refusal && (
            <p
              role="alert"
              data-testid="folder-refused"
              className="px-3 pb-2 pt-1 text-xs text-red-300"
            >
              {refusal}
            </p>
          )}
        </div>
      )}
    </div>
  );
}

FolderPicker.propTypes = {
  value: PropTypes.shape({
    path: PropTypes.string.isRequired,
    name: PropTypes.string.isRequired,
    parent: PropTypes.string,
  }),
  onChange: PropTypes.func.isRequired,
};
