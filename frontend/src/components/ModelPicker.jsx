import React, { useEffect, useId, useRef, useState } from "react";
import { createPortal } from "react-dom";
import PropTypes from "prop-types";
import { Check, ChevronDown } from "lucide-react";
import { useTranslation } from "react-i18next";
import { offeredModels } from "../utils/modelWeights";
import { checkProviders, modelSections, useUnreachableProviders } from "../utils/cloudModels";
import ModelSectionHeading from "./ModelSectionHeading";

/**
 * The model name of the conversation header as a picker (#704), on a
 * conversation and on the new-conversation page. A button showing the name
 * (red "Please select a model" when `attention`: the orphaned conversation)
 * that opens the models as a listbox: the installed ones, then those of each
 * cloud provider under its name (#901). Opening it asks the providers whether
 * they answer; the models of one that does not are greyed and cannot be picked. The list is the one the Model
 * popup offers (`offeredModels`); picking a model other than `currentId` hands
 * it to `onPick`, which the page runs exactly as it runs the Model command's
 * pick. When no model can be offered the open menu says how to get one.
 *
 * Keyboard: Enter, Space, ArrowDown and ArrowUp on the button open it; the
 * arrows, Home and End move, Enter and Space pick, Escape closes and returns
 * the focus to the button, Tab closes. `disabled` closes it too, moving the
 * focus to `fallbackFocusRef` (the button cannot take it any more), and so
 * does a change of `currentId` (another conversation), which gives the focus
 * back to the button.
 *
 * The menu is drawn inside `menuHost` (an element the page anchors, outside
 * the heading the button sits in, so the options never join the heading's
 * accessible name), or right after the button when none is given.
 *
 * `variant` is how the button looks: `inline`, the name inside the header's
 * sentence, or `field`, a full-width field of the conversation settings
 * window's Model section. Either way its accessible name is the model's.
 */
export default function ModelPicker({
  modelName,
  attention = false,
  models,
  currentId,
  onPick,
  disabled = false,
  menuHost = null,
  fallbackFocusRef = null,
  variant = "inline",
  testId,
}) {
  const field = variant === "field";
  const { t } = useTranslation();
  const baseId = useId();
  const listId = `${baseId}-list`;
  const optionId = (index) => `${baseId}-option-${index}`;
  const rootRef = useRef(null);
  const triggerRef = useRef(null);
  const menuRef = useRef(null);
  const popupRef = useRef(null);
  const wasOpenRef = useRef(false);
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const [seenCurrentId, setSeenCurrentId] = useState(currentId);

  const unreachable = useUnreachableProviders();
  const sections = modelSections(offeredModels(models));
  // One place only, this computer: no heading to tell it from another.
  const titled = sections.some(({ provider }) => provider);
  // What the keys move over and pick.
  const offered = sections
    .filter(({ provider }) => !unreachable[provider?.id])
    .flatMap((section) => section.models);
  // The highlighted option always exists, whatever the list became meanwhile.
  const activeIndex = Math.max(0, Math.min(active, offered.length - 1));
  // A picker that becomes disabled (an answer starts, a compaction runs) or
  // whose current model changes under it (another conversation) closes:
  // adjusted while rendering, so no render shows it open.
  if (seenCurrentId !== currentId) {
    setSeenCurrentId(currentId);
    setOpen(false);
  }
  if (open && disabled) setOpen(false);
  const isOpen = open && !disabled;

  const openMenu = (at = null) => {
    const current = offered.findIndex((model) => model.id === currentId);
    setActive(at ?? Math.max(current, 0));
    setOpen(true);
    if (titled) checkProviders();
  };
  const closeMenu = (returnFocus) => {
    setOpen(false);
    if (returnFocus) triggerRef.current?.focus();
  };
  const pick = (model) => {
    if (model.id !== currentId) onPick(model);
    closeMenu(true);
  };

  // The focus moves into the menu on open (the listbox, or the message that
  // says how to get a model), where the keys are handled.
  useEffect(() => {
    if (isOpen) popupRef.current?.focus();
  }, [isOpen]);

  // Closed by itself while open (locked, or another conversation): the focus
  // sat in the menu that just went. The button takes it back, or, locked and
  // unable to, a stable element.
  useEffect(() => {
    if (isOpen) {
      wasOpenRef.current = true;
      return;
    }
    if (!wasOpenRef.current) return;
    wasOpenRef.current = false;
    if (document.activeElement !== document.body) return;
    if (disabled) fallbackFocusRef?.current?.focus();
    else triggerRef.current?.focus();
  }, [isOpen, disabled, fallbackFocusRef]);

  // A press outside closes it, the focus staying where the user put it.
  useEffect(() => {
    if (!isOpen) return undefined;
    const onPress = (event) => {
      const inside = [rootRef.current, menuRef.current].some((el) => el?.contains(event.target));
      if (!inside) setOpen(false);
    };
    document.addEventListener("mousedown", onPress);
    return () => document.removeEventListener("mousedown", onPress);
  }, [isOpen]);

  const onTriggerKeyDown = (event) => {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      if (!isOpen) openMenu();
    }
  };

  const onPopupKeyDown = (event) => {
    const last = offered.length - 1;
    switch (event.key) {
      case "Escape":
        event.preventDefault();
        event.stopPropagation();
        closeMenu(true);
        break;
      case "Tab":
        closeMenu(false);
        break;
      case "ArrowDown":
        event.preventDefault();
        setActive(Math.min(activeIndex + 1, last));
        break;
      case "ArrowUp":
        event.preventDefault();
        setActive(Math.max(activeIndex - 1, 0));
        break;
      case "Home":
        event.preventDefault();
        setActive(0);
        break;
      case "End":
        event.preventDefault();
        setActive(last);
        break;
      case "Enter":
      case " ":
        event.preventDefault();
        if (offered[activeIndex]) pick(offered[activeIndex]);
        break;
      default:
    }
  };

  const menu = isOpen && (
    <div
      ref={menuRef}
      onKeyDown={onPopupKeyDown}
      className={[
        "absolute left-0 top-full z-30 mt-2 rounded-xl p-1.5",
        field ? "w-full" : "w-72 max-w-[80vw]",
        "border border-white/10 bg-[rgba(14,28,25,0.95)] backdrop-blur-[18px] shadow-lg",
        "text-sm font-normal normal-case tracking-normal",
      ].join(" ")}
    >
      {sections.length === 0 ? (
        <p ref={popupRef} tabIndex={-1} className="px-3 py-2 text-gray-300 focus:outline-none">
          {t("chat:modelPicker.empty")}
        </p>
      ) : (
        <ul
          ref={popupRef}
          id={listId}
          role="listbox"
          tabIndex={-1}
          aria-label={t("chat:modelPicker.listLabel")}
          aria-activedescendant={offered.length > 0 ? optionId(activeIndex) : undefined}
          className={`${titled ? "max-h-96" : "max-h-64"} overflow-y-auto custom-scroll focus:outline-none`}
        >
          {sections.map(({ provider, models: listed }) => {
            const away = Boolean(unreachable[provider?.id]);
            const headingId = `${baseId}-section-${provider?.id ?? 0}`;
            const options = listed.map((model) => (
              <Option
                key={model.id}
                id={away ? undefined : optionId(offered.indexOf(model))}
                model={model}
                current={model.id === currentId}
                active={!away && offered.indexOf(model) === activeIndex}
                disabled={away}
                onHover={() => setActive(offered.indexOf(model))}
                onPick={() => pick(model)}
              />
            ));
            if (!titled) return options;
            return (
              <li key={provider?.id ?? 0} role="presentation">
                <ModelSectionHeading id={headingId} provider={provider} unreachable={away} />
                <ul role="group" aria-labelledby={headingId}>
                  {options}
                </ul>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );

  return (
    <span ref={rootRef} className={field ? "relative block" : "relative inline-block align-bottom"}>
      <button
        ref={triggerRef}
        type="button"
        disabled={disabled}
        aria-haspopup="listbox"
        aria-expanded={isOpen}
        aria-controls={isOpen ? listId : undefined}
        data-testid={testId}
        onClick={() => (isOpen ? closeMenu(false) : openMenu())}
        onKeyDown={onTriggerKeyDown}
        className={[
          field
            ? "flex w-full items-center justify-between gap-2 rounded-xl border border-white/15 bg-white/5 px-3.5 py-2.5 text-sm hover:border-white/25 disabled:opacity-60"
            : "inline-flex items-baseline gap-1 rounded-lg px-1.5 -mx-1.5 align-bottom",
          "text-left transition hover:bg-white/10 focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60",
          "disabled:cursor-not-allowed disabled:hover:bg-transparent",
        ].join(" ")}
      >
        <span
          className={[
            "min-w-0 text-left",
            field ? "truncate" : "break-words [overflow-wrap:anywhere]",
            attention ? "text-red-400" : "text-emerald-300",
          ].join(" ")}
          title={attention ? undefined : modelName}
        >
          {attention ? t("chat:conversationHeader.pickerAttention") : modelName}
        </span>
        <ChevronDown
          aria-hidden
          className={`w-4 h-4 shrink-0 self-center transition-transform ${isOpen ? "rotate-180" : ""}`}
        />
      </button>

      {menuHost ? menu && createPortal(menu, menuHost) : menu}
    </span>
  );
}

function Option({ id, model, current, active, disabled, onHover, onPick }) {
  const { t } = useTranslation();
  return (
    <li
      id={id}
      role="option"
      aria-selected={current}
      aria-disabled={disabled || undefined}
      onMouseMove={disabled ? undefined : onHover}
      onClick={disabled ? undefined : onPick}
      className={[
        "flex items-center justify-between gap-3 rounded-lg px-3 py-2",
        disabled ? "cursor-default" : "cursor-pointer",
        active ? "bg-white/10" : "",
        disabled ? "text-gray-500" : current ? "text-emerald-200" : "text-gray-100",
      ].join(" ")}
    >
      <span className="truncate" title={model.name}>
        {model.name}
      </span>
      {current && (
        <span className="inline-flex shrink-0 items-center gap-1 text-xs text-emerald-300">
          <Check className="w-3.5 h-3.5" aria-hidden />
          {t("chat:modelPicker.current")}
        </span>
      )}
    </li>
  );
}

const MODEL = PropTypes.shape({
  id: PropTypes.oneOfType([PropTypes.string, PropTypes.number]).isRequired,
  name: PropTypes.string.isRequired,
});

Option.propTypes = {
  id: PropTypes.string,
  model: MODEL.isRequired,
  current: PropTypes.bool.isRequired,
  active: PropTypes.bool.isRequired,
  disabled: PropTypes.bool.isRequired,
  onHover: PropTypes.func.isRequired,
  onPick: PropTypes.func.isRequired,
};

ModelPicker.propTypes = {
  modelName: PropTypes.string,
  attention: PropTypes.bool,
  models: PropTypes.arrayOf(MODEL).isRequired,
  currentId: PropTypes.oneOfType([PropTypes.string, PropTypes.number]),
  onPick: PropTypes.func.isRequired,
  disabled: PropTypes.bool,
  menuHost: PropTypes.instanceOf(Element),
  fallbackFocusRef: PropTypes.shape({ current: PropTypes.any }),
  variant: PropTypes.oneOf(["inline", "field"]),
  testId: PropTypes.string,
};
