import React, { useEffect, useId, useRef, useState } from "react";
import PropTypes from "prop-types";
import { ChevronRight, Ellipsis, Pencil, Trash2 } from "lucide-react";
import { useTranslation } from "react-i18next";
import { PROVIDER } from "./shared";
import ProviderIcon from "../ProviderIcon";
import ProviderModels from "./ProviderModels";
import useCloseOnEscape from "../modals/useCloseOnEscape";

/**
 * One provider of the Providers card (#901): its name, its type of API, its
 * address and the ends of its key, whether it answers and how many of its
 * models the picker shows. Opened, its table of models; the menu edits or
 * deletes it.
 */
export default function ProviderRow({
  provider,
  unreachable,
  open,
  onToggle,
  onChange,
  onEdit,
  onDelete,
}) {
  const { t } = useTranslation();
  const panelId = useId();
  const { name } = provider;
  const key = !provider.has_key
    ? t("providers:row.noKey")
    : (provider.key_hint ?? t("providers:row.keyUnread"));
  return (
    <li data-testid="provider-row" data-provider={name}>
      <div className="flex items-center gap-2 pr-3">
        <button
          type="button"
          data-testid="provider-toggle"
          aria-expanded={open}
          aria-controls={open ? panelId : undefined}
          onClick={onToggle}
          className="flex min-w-0 flex-1 items-center gap-3.5 rounded-xl px-4 py-3.5 text-left focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60"
        >
          <ProviderIcon reach={provider.reach} className="h-4 w-4 text-[var(--ink-faint)]" />
          <span className="min-w-0 flex-1">
            <span className="block truncate text-[14px] font-medium text-[var(--ink)]">
              {name}
              <span className="font-normal text-[var(--ink-faint)]">
                {" · "}
                {t(`providers:protocol.${provider.protocol}`)}
              </span>
            </span>
            <span className="block truncate text-[12px] text-[var(--ink-faint)]">
              {provider.base_url} · {key}
            </span>
          </span>
          <span
            data-testid="provider-state"
            className="shrink-0 text-right text-[12px] text-[var(--ink-dim)]"
          >
            {t(unreachable ? "providers:row.unreachable" : "providers:row.connected")}
            {" · "}
            {t("providers:row.shown", { count: provider.models_shown })}
          </span>
          <ChevronRight
            aria-hidden
            className={`h-4 w-4 shrink-0 text-[var(--ink-faint)] transition-transform ${open ? "rotate-90" : ""}`}
          />
        </button>
        <RowMenu name={name} onEdit={onEdit} onDelete={onDelete} />
      </div>
      {open && (
        <div
          id={panelId}
          role="region"
          aria-label={t("providers:row.models", { name })}
          className="border-t border-[var(--line)]"
        >
          <ProviderModels provider={provider} onChange={onChange} />
        </div>
      )}
    </li>
  );
}

const MENU_ITEM =
  "flex w-full items-center gap-2 rounded-lg px-3 py-2 text-left text-[13px] text-gray-100 hover:bg-white/10";

function RowMenu({ name, onEdit, onDelete }) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const rootRef = useRef(null);
  const buttonRef = useRef(null);
  useCloseOnEscape(open, () => {
    setOpen(false);
    buttonRef.current?.focus();
  });
  useEffect(() => {
    if (!open) return undefined;
    const onPress = (event) => {
      if (!rootRef.current?.contains(event.target)) setOpen(false);
    };
    document.addEventListener("mousedown", onPress);
    return () => document.removeEventListener("mousedown", onPress);
  }, [open]);

  const run = (action) => () => {
    setOpen(false);
    action();
  };
  return (
    <div ref={rootRef} className="relative">
      <button
        ref={buttonRef}
        type="button"
        data-testid="provider-menu"
        aria-label={t("providers:row.menu", { name })}
        aria-expanded={open}
        onClick={() => setOpen((shown) => !shown)}
        className="flex h-8 w-8 items-center justify-center rounded-lg text-[var(--ink-dim)] hover:bg-white/10 hover:text-[var(--ink)] focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60"
      >
        <Ellipsis aria-hidden className="h-4 w-4" />
      </button>
      {open && (
        <div className="absolute right-0 top-full z-20 mt-1 w-44 rounded-xl border border-white/10 bg-[rgba(14,28,25,0.95)] p-1.5 shadow-lg backdrop-blur-[18px]">
          <button
            type="button"
            data-testid="provider-edit"
            onClick={run(onEdit)}
            className={MENU_ITEM}
          >
            <Pencil aria-hidden className="h-4 w-4 text-gray-400" />
            {t("providers:row.edit")}
          </button>
          <button
            type="button"
            data-testid="provider-delete"
            onClick={run(onDelete)}
            className={MENU_ITEM}
          >
            <Trash2 aria-hidden className="h-4 w-4 text-gray-400" />
            {t("providers:row.delete")}
          </button>
        </div>
      )}
    </div>
  );
}

RowMenu.propTypes = {
  name: PropTypes.string.isRequired,
  onEdit: PropTypes.func.isRequired,
  onDelete: PropTypes.func.isRequired,
};

ProviderRow.propTypes = {
  provider: PROVIDER.isRequired,
  unreachable: PropTypes.bool.isRequired,
  open: PropTypes.bool.isRequired,
  onToggle: PropTypes.func.isRequired,
  onChange: PropTypes.func.isRequired,
  onEdit: PropTypes.func.isRequired,
  onDelete: PropTypes.func.isRequired,
};
