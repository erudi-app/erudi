import React, { useEffect, useId, useRef, useState } from "react";
import { createPortal } from "react-dom";
import PropTypes from "prop-types";
import { FileDown, FoldVertical, Gauge, Paperclip, Plus } from "lucide-react";
import { useTranslation } from "react-i18next";

// The icon of each command the menu can offer (`PLUS_MENU_COMMANDS`).
const COMMAND_ICONS = {
  compact: FoldVertical,
  context: Gauge,
  export: FileDown,
};

// The menu's items that can take the focus, in order.
const enabledItems = (menu) =>
  Array.from(menu?.querySelectorAll('[role="menuitem"]') ?? []).filter((item) => !item.disabled);

/**
 * The composer's "+" (1.6.0): a green button left of the message box that
 * opens a menu above the composer. Its first item adds photos and files (the
 * composer's own file picker, `onAttach`; `attachLabel` says what this model
 * takes and `attachHint`, its tooltip, that files can also be pasted or
 * dropped, a folder too; `attachDisabled` when the caps are reached); then, after a line, one
 * item per command of `commands` (the "+" menu's commands the page offers,
 * from the registry), each with its slash form as a hint, run through
 * `onCommand` exactly as typing it does. On the new-conversation page and in
 * the Arena no command is offered: the menu holds the attach item alone.
 *
 * The menu is drawn in `menuHost` (outside the composer's pill, whose
 * overflow is hidden), above the composer or, with `placement="below"`, under
 * it (the home page). Keyboard: Enter, Space and the arrows on the button
 * open it on an item; the arrows, Home and End move between the items, Enter
 * and Space run one, Escape closes it and gives the focus back to the button
 * (an Escape the menu takes is never the page's: an answer is not stopped),
 * Tab closes it and goes on to `nextFocusRef` (the message box), Shift+Tab
 * back to the button. With every item greyed the focus stays on the button,
 * where Escape and Tab close it the same way. A press outside closes it too.
 */
export default function PlusMenu({
  menuHost,
  disabled = false,
  attachLabel,
  attachHint,
  attachDisabled = false,
  onAttach,
  commands = [],
  onCommand,
  placement = "above",
  nextFocusRef = null,
}) {
  const { t } = useTranslation();
  const menuId = useId();
  const buttonRef = useRef(null);
  const menuRef = useRef(null);
  const [open, setOpen] = useState(false);
  // Which item takes the focus when the menu opens: the first or the last.
  const [openAt, setOpenAt] = useState("first");
  if (open && disabled) setOpen(false);
  const isOpen = open && !disabled;

  useEffect(() => {
    if (!isOpen) return;
    const enabled = enabledItems(menuRef.current);
    (openAt === "last" ? enabled.at(-1) : enabled[0])?.focus();
  }, [isOpen, openAt]);

  useEffect(() => {
    if (!isOpen) return undefined;
    const onPress = (event) => {
      const inside = [buttonRef.current, menuRef.current].some((el) => el?.contains(event.target));
      if (!inside) setOpen(false);
    };
    document.addEventListener("mousedown", onPress);
    return () => document.removeEventListener("mousedown", onPress);
  }, [isOpen]);

  const openMenu = (at) => {
    setOpenAt(at);
    setOpen(true);
  };
  const close = (returnFocus) => {
    setOpen(false);
    if (returnFocus) buttonRef.current?.focus();
  };
  // The focus goes back to the button first, so a popup the command opens
  // hands it back there when it closes.
  const run = (action) => {
    close(true);
    action();
  };

  // Escape and Tab while the menu is open, on an item or on the button.
  const closeOnKey = (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      close(true);
      return true;
    }
    if (event.key === "Tab") {
      // The menu sits before the composer in the page: Tab goes on to the
      // message box, never back through what precedes it.
      event.preventDefault();
      close(false);
      if (event.shiftKey || !nextFocusRef?.current) buttonRef.current?.focus();
      else nextFocusRef.current.focus();
      return true;
    }
    return false;
  };

  const onButtonKeyDown = (event) => {
    if (isOpen && closeOnKey(event)) return;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      openMenu(event.key === "ArrowUp" ? "last" : "first");
    }
  };

  const onMenuKeyDown = (event) => {
    if (closeOnKey(event)) return;
    const enabled = enabledItems(menuRef.current);
    const at = enabled.indexOf(document.activeElement);
    const move = (index) => enabled[(index + enabled.length) % enabled.length]?.focus();
    switch (event.key) {
      case "ArrowDown":
        event.preventDefault();
        move(at + 1);
        break;
      case "ArrowUp":
        event.preventDefault();
        move(at < 0 ? -1 : at - 1);
        break;
      case "Home":
        event.preventDefault();
        move(0);
        break;
      case "End":
        event.preventDefault();
        move(-1);
        break;
      default:
    }
  };

  const itemClass = [
    "group flex w-full items-center gap-3 rounded-xl px-3 py-2 text-left text-sm text-gray-100",
    "transition hover:bg-[#34d399]/10 focus:bg-[#34d399]/10 focus:outline-none",
    "disabled:cursor-not-allowed disabled:opacity-40 disabled:hover:bg-transparent",
  ].join(" ");
  const iconClass = "h-4 w-4 shrink-0 text-gray-300 transition group-hover:text-[#34d399]";

  const menu = isOpen && (
    <div
      ref={menuRef}
      id={menuId}
      role="menu"
      aria-label={t("chat:plusMenu.open")}
      data-testid="plus-menu"
      data-placement={placement}
      onKeyDown={onMenuKeyDown}
      className={[
        "absolute left-0 z-40 w-80 max-w-full rounded-[18px] p-1.5",
        placement === "below" ? "top-full mt-2" : "bottom-full mb-2",
        "border border-white/10 bg-[rgba(22,40,36,0.92)] backdrop-blur-[18px] saturate-[1.4]",
        "shadow-[0_10px_30px_-6px_rgba(0,0,0,0.5)]",
      ].join(" ")}
    >
      <button
        type="button"
        role="menuitem"
        data-testid="plus-menu-attach"
        title={attachHint}
        disabled={attachDisabled}
        onClick={() => run(onAttach)}
        className={itemClass}
      >
        <Paperclip className={iconClass} aria-hidden />
        <span className="min-w-0 truncate">{attachLabel}</span>
      </button>
      {commands.length > 0 && <div role="separator" className="mx-2 my-1 h-px bg-white/10" />}
      {commands.map((command) => {
        const Icon = COMMAND_ICONS[command.name];
        return (
          <button
            key={command.name}
            type="button"
            role="menuitem"
            data-testid={`plus-menu-${command.name}`}
            onClick={() => run(() => onCommand({ name: command.name, arg: null }))}
            className={itemClass}
          >
            <Icon className={iconClass} aria-hidden />
            <span className="min-w-0 truncate">{t(`chat:plusMenu.${command.name}`)}</span>
            {/* The slash form comes from the registry: a command's name is
                never interface copy. */}
            <span aria-hidden className="ml-auto pl-3 font-mono text-xs text-gray-400">
              {`/${command.name}`}
            </span>
          </button>
        );
      })}
    </div>
  );

  return (
    <>
      <button
        ref={buttonRef}
        type="button"
        data-testid="plus-menu-button"
        aria-label={t("chat:plusMenu.open")}
        title={t("chat:plusMenu.open")}
        aria-haspopup="menu"
        aria-expanded={isOpen}
        aria-controls={isOpen ? menuId : undefined}
        disabled={disabled}
        onClick={() => (isOpen ? close(false) : openMenu("first"))}
        onKeyDown={onButtonKeyDown}
        className={[
          "ml-2 md:ml-3 inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg",
          "text-[#34d399] transition hover:bg-[#34d399]/10 hover:text-emerald-200",
          "focus:outline-none focus-visible:ring-2 focus-visible:ring-[#34d399]/60",
          "disabled:cursor-not-allowed disabled:opacity-40 disabled:hover:bg-transparent",
        ].join(" ")}
      >
        <Plus className="h-5 w-5" aria-hidden />
      </button>
      {menu && menuHost && createPortal(menu, menuHost)}
    </>
  );
}

PlusMenu.propTypes = {
  menuHost: PropTypes.instanceOf(Element),
  disabled: PropTypes.bool,
  attachLabel: PropTypes.string.isRequired,
  attachHint: PropTypes.string,
  attachDisabled: PropTypes.bool,
  onAttach: PropTypes.func.isRequired,
  commands: PropTypes.arrayOf(PropTypes.shape({ name: PropTypes.string.isRequired })),
  onCommand: PropTypes.func,
  placement: PropTypes.oneOf(["above", "below"]),
  nextFocusRef: PropTypes.shape({ current: PropTypes.any }),
};
