import React, { useState, useRef, useEffect, useId } from "react";
import PropTypes from "prop-types";
import { ArrowRight, FileText, Plus, Square, X } from "lucide-react";
import { useTranslation } from "react-i18next";
import PlusMenu from "./PlusMenu";
import useUsableSkills from "../shared/hooks/useUsableSkills";
import { matchCommands, parseSlashCommand, plusMenuCommands } from "../utils/slashCommands";
import { IMAGE_EXTENSIONS, MAX_IMAGE_BYTES, SUPPORTED_IMAGE_TYPES } from "../utils/imageLimits";
import { SIGNATURE_BYTES, sniffImageType } from "../utils/imageSignature";
import {
  getDraft,
  mergeRestoredText,
  queueRestore,
  setDraft,
  subscribeRestore,
  takeRestores,
} from "../shared/composerDrafts";

const DEFAULT_MAX_IMAGES = 4;

// Documents (#492): exactly the set the Knowledge Base parser handles, so a
// file accepted here is a file the backend's DocumentReader can read.
const SUPPORTED_DOCUMENT_EXTENSIONS = [".pdf", ".docx", ".xlsx", ".csv", ".txt", ".md"];
const SUPPORTED_ACCEPT = [...SUPPORTED_IMAGE_TYPES, ...SUPPORTED_DOCUMENT_EXTENSIONS].join(",");
// Per-file gate mirroring the image one. 50 MB is far above any document these
// deterministic parsers are meant for and still bounds the parse time of a
// pathological file; what actually reaches the model is bounded separately by
// the backend's per-question character budget.
const MAX_DOCUMENT_BYTES = 50 * 1024 * 1024;
// Per-question file count. A dropped FOLDER counts as one entry here: the
// backend walks it and applies its own file-count cap.
const DEFAULT_MAX_ATTACHMENTS = 10;

const hasExtension = (name, extensions) => {
  const lower = (name || "").toLowerCase();
  return extensions.some((ext) => lower.endsWith(ext));
};

// Images keep their own pipeline (bytes + vision gating); everything else is a
// document candidate, judged on its extension.
const looksLikeImage = (file) =>
  file.type?.startsWith("image/") || hasExtension(file.name, IMAGE_EXTENSIONS);

// The MIME type an image file's bytes announce, once the browser has decoded
// them too; null for anything else (text renamed .png, truncated data, ...).
const verifiedImageType = async (file) => {
  try {
    const head = new Uint8Array(await file.slice(0, SIGNATURE_BYTES).arrayBuffer());
    const mime = sniffImageType(head);
    if (!mime || !SUPPORTED_IMAGE_TYPES.includes(mime)) return null;
    const bitmap = await createImageBitmap(file);
    bitmap.close?.();
    return mime;
  } catch {
    // Unreadable or undecodable: the caller reports it as an unreadable image.
    return null;
  }
};

// The data URL of a blob, or null when the reader fails.
const readAsDataUrl = (blob) =>
  new Promise((resolve) => {
    const reader = new FileReader();
    reader.onerror = () => resolve(null);
    reader.onload = () => resolve(reader.result);
    reader.readAsDataURL(blob);
  });

// The highlighted entry of a drop-up that scrolls stays in sight.
const showHighlighted = (option) => option?.scrollIntoView?.({ block: "nearest" });

function QuestionInputBody({
  placeholder,
  // Takes the keyboard focus when it mounts (the home page started over).
  autoFocus = false,
  onSend,
  onStop,
  answering = false,
  // The square's tooltip: the Arena's says "the answers".
  stopLabel,
  disabled = false,
  // Why sending waits (a permission card waits for the user's answer): the
  // text stays editable and the commands run, but no message goes out; the
  // send button is disabled and its tooltip says this. Stop stays beside it.
  sendBlockedReason = null,
  // The "+" menu follows the composer unless the page says otherwise: a
  // conversation without a usable model keeps it, for its commands.
  plusMenuDisabled = disabled,
  // Commands the "+" menu leaves out although the page offers them (export
  // on an ephemeral conversation, which can only refuse), and where it opens:
  // above the composer, or below it on the home page.
  plusMenuHidden = [],
  plusMenuPlacement = "above",
  className = "",
  canAttachImages = true,
  // The Arena composer serves several models: its notice says "none of them",
  // and its commands run for every panel.
  severalModels = false,
  maxImages = DEFAULT_MAX_IMAGES,
  maxAttachments = DEFAULT_MAX_ATTACHMENTS,
  // Slash commands (#585): the registry entries this page offers, and what
  // runs one. Without commands the composer has no drop-up and every message
  // goes to the model. The "+" menu offers those of them it
  // lists (`plusMenuCommands`), after adding files.
  commands = [],
  onCommand,
  // The registry's commands this page does not offer: typed exactly, they
  // send nothing and `onUnavailableCommand` says why (never listed).
  unavailableCommands = [],
  onUnavailableCommand,
  // Arrow Up in an empty composer: the conversation's (or the Arena's) last
  // queued message comes back (the page restores it through `queueRestore`).
  // Returns whether one did; without one the key does what it always does.
  onRecallQueued,
  // Where this composer's unsent content is kept (shared/composerDrafts.js):
  // the conversation id, "new" or "arena". Without one nothing is kept.
  draftKey,
}) {
  const { t } = useTranslation();
  const effectivePlaceholder = placeholder ?? t("chat:composer.placeholder");
  // The composer is mounted per `draftKey` (see the default export), so the
  // draft is read once, here.
  const [initialDraft] = useState(() => getDraft(draftKey));
  const [value, setValue] = useState(initialDraft.text);
  const [images, setImages] = useState(initialDraft.images);
  const [imagePaths, setImagePaths] = useState(initialDraft.imagePaths);
  // Attached documents and folders: {name, path}. Only the path travels.
  const [attachments, setAttachments] = useState(initialDraft.attachments);
  useEffect(() => {
    setDraft(draftKey, { text: value, images, imagePaths, attachments });
  }, [draftKey, value, images, imagePaths, attachments]);

  // An image read or a restore can finish after the user switched
  // conversation (this composer is gone by then): what it brings is merged
  // into the draft of the conversation it started in, never into the state of
  // a composer that no longer exists.
  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);
  const appendImage = (dataUrl, path) => {
    if (mountedRef.current) {
      setImages((prev) => (prev.length >= maxImages ? prev : [...prev, dataUrl]));
      setImagePaths((prev) => (prev.length >= maxImages ? prev : [...prev, path]));
      return;
    }
    const draft = getDraft(draftKey);
    if (draft.images.length < maxImages) {
      setDraft(draftKey, {
        ...draft,
        images: [...draft.images, dataUrl],
        imagePaths: [...draft.imagePaths, path],
      });
    }
  };
  const [dragging, setDragging] = useState(false);
  const [plusMenuHost, setPlusMenuHost] = useState(null);
  const [attachError, setAttachError] = useState("");
  // A refusal belongs to the model it was said for: reset it during render
  // when the vision capability changes (no effect, no extra paint).
  const [errorFor, setErrorFor] = useState(canAttachImages);
  if (errorFor !== canAttachImages) {
    setErrorFor(canAttachImages);
    setAttachError("");
  }
  const textareaRef = useRef(null);
  const fileInputRef = useRef(null);
  // The drop-up: the commands and skills matching what is typed, the highlighted one,
  // and the text it was closed on with Escape (it stays closed until the
  // text changes).
  const listId = useId();
  const [highlight, setHighlight] = useState(0);
  const [dismissedFor, setDismissedFor] = useState(null);
  // The skills follow the page's commands: read when a slash is typed, so the
  // list is the one of now.
  const skills = useUsableSkills(!disabled && /^\/\S*$/.test(value));
  const matches = disabled ? [] : matchCommands(value, [...commands, ...skills]);
  const menuOpen = matches.length > 0 && value !== dismissedFor;
  const highlighted = menuOpen ? matches[Math.min(highlight, matches.length - 1)] : null;
  const optionId = (name) => `${listId}-${name}`;

  const stopMode = answering && typeof onStop === "function";
  const effectiveStopLabel = stopLabel ?? t("chat:composer.stop");
  const canSend =
    !disabled &&
    !sendBlockedReason &&
    (value.trim() !== "" || images.length > 0 || attachments.length > 0);
  const sendBlockedId = useId();

  // Clipboard images have no source path, so persist their bytes to a real file
  // and use that path; otherwise they'd be stored as a bare [image] placeholder
  // and vanish on reload (#136). File-origin images already have a path.
  const persistPastedImage = async (dataUrl) => {
    if (!window.imageAPI?.savePasted) {
      return "";
    }
    try {
      return (await window.imageAPI.savePasted(dataUrl)) || "";
    } catch {
      return "";
    }
  };

  // Documents and folders (#492): collected as {name, path} and capped, with
  // the same reject-early discipline as images. Returns the error to show, or
  // "" when everything was accepted.
  const collectAttachments = (candidates) => {
    const accepted = [];
    let message = "";
    for (const { file, isFolder } of candidates) {
      if (!isFolder && !hasExtension(file.name, SUPPORTED_DOCUMENT_EXTENSIONS)) {
        message = t("chat:composer.errors.unsupportedDocument");
        continue;
      }
      if (!isFolder && file.size > MAX_DOCUMENT_BYTES) {
        message = t("chat:composer.errors.documentTooLarge");
        continue;
      }
      // The backend reads the file itself, on this machine: without a real path
      // there is nothing to attach (a pasted item with no file origin).
      const path = window.electron?.getFilePath?.(file) || "";
      if (!path) {
        message = t("chat:composer.errors.noFilePath");
        continue;
      }
      accepted.push({ name: file.name, path });
    }
    const remaining = Math.max(0, maxAttachments - attachments.length);
    if (accepted.length > remaining) {
      message = t("chat:composer.errors.tooManyFiles", { count: maxAttachments });
    }
    const toAdd = accepted.slice(0, remaining);
    if (toAdd.length) {
      setAttachments((prev) => [...prev, ...toAdd]);
    }
    return message;
  };

  const addFiles = async (files, folderCandidates = []) => {
    const list = Array.from(files || []);
    const imageFiles = list.filter(looksLikeImage);
    const documentFiles = list.filter((file) => !looksLikeImage(file));

    let message = collectAttachments([
      ...documentFiles.map((file) => ({ file, isFolder: false })),
      ...folderCandidates.map((file) => ({ file, isFolder: true })),
    ]);

    // Images keep their own gate: a non-vision model never collects an image
    // the backend would just strip (#133). Documents are model-agnostic.
    // The refusal is said, not silent: a dropped photo that vanishes reads as
    // a broken composer.
    if (!canAttachImages) {
      // One message area: a document refusal in the same drop explains a
      // missing document, and the image is plainly not attached either, so it
      // wins over the vision notice.
      setAttachError(
        message ||
          (imageFiles.length
            ? t(`chat:composer.errors.${severalModels ? "noVisionAny" : "noVision"}`)
            : "")
      );
      return;
    }
    // Validate before anything touches disk or the model: reject unsupported
    // formats (e.g. SVG) and oversized files instead of failing the turn later.
    const supported = [];
    for (const file of imageFiles) {
      if (!SUPPORTED_IMAGE_TYPES.includes(file.type)) {
        message = t("chat:composer.errors.unsupportedFormat");
      } else if (file.size > MAX_IMAGE_BYTES) {
        message = t("chat:composer.errors.tooLarge");
      } else {
        supported.push(file);
      }
    }
    if (supported.length === 0) {
      setAttachError(message);
      return;
    }

    // A name and a declared type prove nothing (#760): the bytes must be a
    // supported image and the browser must decode them. Verify first, one file
    // at a time (a decode holds the whole bitmap), and only then apply the
    // per-model budget, so a refused file never takes a slot from a good one.
    const remaining = Math.max(0, maxImages - images.length);
    const toAdd = [];
    let dropped = false;
    let unreadable = false;
    for (const file of supported) {
      if (toAdd.length >= remaining) {
        dropped = true;
        break;
      }
      const mime = await verifiedImageType(file);
      if (mime) {
        toAdd.push({ file, mime });
      } else {
        unreadable = true;
      }
    }

    // Attach in the order the files were picked.
    for (const { file, mime } of toAdd) {
      // The data URL carries the detected type, not the declared one.
      const result = await readAsDataUrl(file.slice(0, file.size, mime));
      if (typeof result !== "string" || !result.startsWith("data:image/")) {
        unreadable = true;
        continue;
      }
      const knownPath = window.electron?.getFilePath?.(file) || "";
      // No source path (clipboard paste) -> persist to disk to obtain one.
      const filePath = knownPath || (await persistPastedImage(result));
      appendImage(result, filePath);
    }

    // The composer is gone (another conversation): nobody reads the message.
    if (!mountedRef.current) {
      return;
    }

    // One message: the budget outranks an unreadable file, which outranks an
    // earlier format or size refusal.
    if (dropped) {
      setAttachError(t("chat:composer.errors.tooMany", { count: maxImages }));
    } else if (unreadable) {
      setAttachError(t("chat:composer.errors.unreadable"));
    } else {
      setAttachError(message);
    }
  };

  const removeImage = (idx) => {
    setImages((prev) => prev.filter((_, i) => i !== idx));
    setImagePaths((prev) => prev.filter((_, i) => i !== idx));
    setAttachError("");
  };

  const removeAttachment = (idx) => {
    setAttachments((prev) => prev.filter((_, i) => i !== idx));
    setAttachError("");
  };

  // Put a message back in the composer (taking a message back, a queued
  // message returning). The text goes above what is already typed, separated
  // by a blank line; images and documents are appended. The caps are not
  // applied here: sending checks them. An image comes with the path it was
  // sent from; only an image with no path (a pasted image the backend no
  // longer holds) is saved again as a pasted image, to get one. An image
  // picked from disk keeps its own path and is never copied. A failed save
  // leaves the path empty.
  const restoreContent = async ({
    text = "",
    images: restoredImages = [],
    imagePaths: restoredPaths = [],
    attachments: restoredAttachments = [],
  } = {}) => {
    const paths = await Promise.all(
      restoredImages.map(async (dataUrl, i) =>
        restoredPaths[i] ? restoredPaths[i] : await persistPastedImage(dataUrl)
      )
    );
    const added = restoredAttachments.map((a) => ({ ...a }));
    if (!mountedRef.current) {
      // This composer is gone (the images took time to save): the content,
      // now with paths of its own, waits for the composer of the same
      // conversation, whichever instance that is.
      queueRestore(draftKey, {
        text,
        images: restoredImages,
        imagePaths: paths,
        attachments: added,
      });
      return;
    }
    setValue((current) => mergeRestoredText(current, text));
    setImages((current) => [...current, ...restoredImages]);
    setImagePaths((current) => [...current, ...paths]);
    setAttachments((current) => [...current, ...added]);
    setDismissedFor(null);
    textareaRef.current?.focus();
  };

  // What was queued for this conversation while no composer could take it
  // (the take-back's answer came after a navigation) is taken now, and
  // whatever is queued later is taken as it arrives.
  const restoreRef = useRef(restoreContent);
  useEffect(() => {
    restoreRef.current = restoreContent;
  });
  useEffect(() => {
    const drain = () => {
      takeRestores(draftKey).forEach((content) => restoreRef.current(content));
    };
    drain();
    return subscribeRestore(draftKey, drain);
  }, [draftKey]);

  const updateValue = (next) => {
    // Any edit reopens the drop-up: Escape only holds for the text it closed on.
    if (next !== value) {
      setDismissedFor(null);
    }
    setValue(next);
    setHighlight(0);
  };

  // A command never reaches the model; the composer is cleared, and the
  // attachments stay for the next message.
  const runCommand = (command) => {
    onCommand?.(command);
    updateValue("");
    setDismissedFor(null);
  };

  // A skill is part of the message: its name is written, and the user goes on.
  const pick = (entry) => {
    if (entry.skill) {
      updateValue(`/${entry.name} `);
      textareaRef.current?.focus();
    } else {
      runCommand({ name: entry.name, arg: null });
    }
  };

  const handleSend = () => {
    const trimmed = value.trim();
    if (!trimmed && images.length === 0 && attachments.length === 0) {
      return;
    }
    const command = commands.length > 0 ? parseSlashCommand(trimmed, commands) : null;
    if (command) {
      runCommand(command);
      return;
    }
    const unavailable = parseSlashCommand(trimmed, unavailableCommands);
    if (unavailable) {
      onUnavailableCommand?.(unavailable);
      updateValue("");
      setDismissedFor(null);
      return;
    }
    // Nothing goes out while sending waits; what is typed stays.
    if (sendBlockedReason) {
      return;
    }
    // The caps bind a send, wherever the content came from (a restore adds
    // past them).
    if (images.length > maxImages) {
      setAttachError(t("chat:composer.errors.tooMany", { count: maxImages }));
      return;
    }
    if (attachments.length > maxAttachments) {
      setAttachError(t("chat:composer.errors.tooManyFiles", { count: maxAttachments }));
      return;
    }
    onSend?.(
      trimmed,
      images,
      imagePaths,
      attachments.map((a) => a.path)
    );
    setValue("");
    setImages([]);
    setImagePaths([]);
    setAttachments([]);
    setAttachError("");
    resizeTextarea();
  };

  const handleKeyDown = (e) => {
    // An input method (Chinese, Japanese) is composing: its Enter confirms a
    // character, never a command or a message.
    if (e.nativeEvent?.isComposing || e.keyCode === 229) {
      return;
    }
    if (menuOpen) {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        const step = e.key === "ArrowDown" ? 1 : -1;
        const current = matches.indexOf(highlighted);
        setHighlight((current + step + matches.length) % matches.length);
        return;
      }
      if (e.key === "Tab") {
        e.preventDefault();
        updateValue(`/${highlighted.name}${highlighted.skill ? " " : ""}`);
        return;
      }
      if (e.key === "Escape") {
        e.preventDefault();
        setDismissedFor(value);
        return;
      }
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        // A complete command runs as typed, and a skill's whole name is a
        // message; a partial name picks the highlight.
        if (parseSlashCommand(value, commands) || value === `/${highlighted.name}`) handleSend();
        else pick(highlighted);
        return;
      }
    }
    if (
      e.key === "ArrowUp" &&
      onRecallQueued &&
      value.trim() === "" &&
      images.length === 0 &&
      attachments.length === 0 &&
      onRecallQueued()
    ) {
      e.preventDefault();
      return;
    }
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const handlePaste = (e) => {
    const items = e.clipboardData?.items;
    if (!items) {
      return;
    }
    const files = [];
    for (const item of items) {
      if (item.kind === "file" && item.type.startsWith("image/")) {
        const f = item.getAsFile();
        if (f) {
          files.push(f);
        }
      }
    }
    // Rich text copied from a spreadsheet or a page carries an image next to
    // its text: on a model without vision the text must still paste.
    if (files.length && !canAttachImages && e.clipboardData.getData?.("text/plain")) {
      return;
    }
    if (files.length) {
      e.preventDefault();
      addFiles(files);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    if (!e.dataTransfer?.files?.length) {
      return;
    }
    // A dropped FOLDER is only reliably identifiable through the entry API:
    // its File has no extension and no type, which no size or name check can
    // tell apart from an extension-less file. Where the API is missing the
    // folder falls through to the file lane and is rejected as unsupported --
    // honest, and never a silently empty attachment.
    const folders = [];
    const dropped = [];
    const items = e.dataTransfer.items ? Array.from(e.dataTransfer.items) : [];
    if (items.length) {
      for (const item of items) {
        if (item.kind !== "file") {
          continue;
        }
        const file = item.getAsFile?.();
        if (!file) {
          continue;
        }
        if (item.webkitGetAsEntry?.()?.isDirectory) {
          folders.push(file);
        } else {
          dropped.push(file);
        }
      }
      addFiles(dropped, folders);
      return;
    }
    addFiles(e.dataTransfer.files);
  };

  const resizeTextarea = () => {
    const el = textareaRef.current;
    if (el) {
      el.style.height = "auto";
      el.style.height = Math.min(el.scrollHeight, 160) + "px";
    }
  };
  useEffect(() => {
    resizeTextarea();
  }, [value]);

  return (
    <div className={["relative w-full", className].join(" ")}>
      {/* Where the "+" menu is drawn: above the composer, outside the pill. */}
      <div ref={setPlusMenuHost} />
      {/* The command drop-up: above the whole composer, outside the pill
          (whose overflow is hidden). */}
      {menuOpen && (
        <ul
          id={listId}
          role="listbox"
          aria-label={t("chat:commands.listLabel")}
          className={[
            "absolute bottom-full left-0 right-0 mb-2 z-40 max-h-96 overflow-y-auto py-1.5 custom-scroll",
            "rounded-[18px] border border-white/10",
            "bg-[rgba(18,34,30,0.92)] backdrop-blur-[18px] saturate-[1.4]",
            "shadow-[0_10px_30px_-6px_rgba(0,0,0,0.5)]",
          ].join(" ")}
        >
          {matches.map((command, at) => {
            const active = command === highlighted;
            return (
              <React.Fragment key={command.name}>
                {command.skill && !matches[at - 1]?.skill && (
                  <li
                    role="presentation"
                    className="px-4 pb-1 pt-2.5 text-[11px] font-semibold uppercase tracking-[0.12em] text-gray-400"
                  >
                    {t("skills:menu")}
                  </li>
                )}
                <li
                  id={optionId(command.name)}
                  role="option"
                  aria-selected={active}
                  data-command={command.name}
                  // What a skill says of itself reaches no log.
                  data-private={command.skill ? "" : undefined}
                  // Keep the focus in the textarea while clicking.
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => pick(command)}
                  onMouseEnter={() => setHighlight(at)}
                  ref={active ? showHighlighted : undefined}
                  className={[
                    "flex items-baseline gap-3 px-4 py-2 cursor-pointer",
                    active ? "bg-emerald-500/15" : "hover:bg-white/5",
                  ].join(" ")}
                >
                  <span
                    className="max-w-[60%] shrink-0 truncate font-mono text-sm text-emerald-300"
                    title={`/${command.name}`}
                  >{`/${command.name}`}</span>
                  <span className="text-xs text-gray-300/80 truncate">
                    {command.skill
                      ? command.description
                      : t(
                          `${severalModels ? "arena" : "chat"}:commands.${command.name}.description`
                        )}
                  </span>
                </li>
              </React.Fragment>
            );
          })}
        </ul>
      )}
      {/* Attached images live in their own glass panel (matching the chat
          header) above the composer; the text input yields beneath it. */}
      {(images.length > 0 || attachments.length > 0 || attachError) && (
        <div
          className={[
            "mb-2 w-full rounded-[20px] p-2.5",
            "border border-white/10",
            "bg-[rgba(22,40,36,0.45)] backdrop-blur-[18px] saturate-[1.4]",
            "shadow-[0_10px_30px_-6px_rgba(0,0,0,0.5)]",
          ].join(" ")}
        >
          {images.length > 0 && (
            <div className="flex flex-wrap gap-2">
              {images.map((src, idx) => (
                <div key={idx} className="relative">
                  <img
                    data-testid="composer-image"
                    src={src}
                    alt={t("chat:composer.attachmentAlt", { index: idx + 1 })}
                    className="h-20 w-20 object-cover rounded-xl border border-white/10"
                  />
                  <button
                    type="button"
                    onClick={() => removeImage(idx)}
                    aria-label={t("chat:composer.removeImage")}
                    className="absolute -top-2 -right-2 rounded-full bg-black/70 p-0.5 text-white/90 hover:text-white"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
              {/* Add-another tile: opens the same picker as the "+" menu. */}
              {canAttachImages && images.length < maxImages && (
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  disabled={disabled}
                  aria-label={t("chat:composer.addImage")}
                  title={t("chat:composer.addAnotherImage")}
                  className="h-20 w-20 flex items-center justify-center rounded-xl border border-dashed border-white/25 text-white/60 hover:text-white hover:border-white/50 disabled:opacity-40 transition"
                >
                  <Plus className="h-6 w-6" />
                </button>
              )}
            </div>
          )}
          {/* Attached documents and folders: a chip per entry (#492). Only the
              name is shown -- the content is read by the backend, not here. */}
          {attachments.length > 0 && (
            <div className={`flex flex-wrap gap-2 ${images.length > 0 ? "mt-2" : ""}`}>
              {attachments.map((attachment, idx) => (
                <span
                  key={`${attachment.path}-${idx}`}
                  data-testid="composer-attachment"
                  className="inline-flex items-center gap-1.5 max-w-full rounded-xl border border-white/10 bg-black/20 px-2 py-1 text-xs text-white/85"
                >
                  <FileText className="h-3.5 w-3.5 shrink-0 text-white/60" />
                  <span className="truncate max-w-[14rem]">{attachment.name}</span>
                  <button
                    type="button"
                    onClick={() => removeAttachment(idx)}
                    aria-label={t("chat:composer.removeFile")}
                    className="text-white/60 hover:text-white"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </span>
              ))}
            </div>
          )}
          {attachError && (
            <p className="mt-2 text-xs text-red-300/90" role="alert">
              {attachError}
            </p>
          )}
        </div>
      )}

      {/* Panel "glassy" with emerald-900 tint */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        className={[
          "relative flex items-center w-full rounded-[20px] overflow-hidden",
          "border",
          dragging ? "border-emerald-400/60" : "border-emerald-200/20",
          "bg-emerald-200/5 backdrop-blur-[10px] saturate-[1.3]",
          "shadow-[0_10px_30px_-6px_rgba(0,0,0,0.5),0_2px_6px_-1px_rgba(0,0,0,0.45)]",
        ].join(" ")}
      >
        {/* Frost overlays with emerald tint */}
        <div
          aria-hidden
          className="pointer-events-none absolute inset-0 rounded-[20px] mix-blend-overlay"
          style={{
            background:
              "linear-gradient(180deg, rgba(16,185,129,0.12) 0%, rgba(16,185,129,0.06) 28%, rgba(16,185,129,0.02) 60%, rgba(16,185,129,0) 100%)",
          }}
        />
        <div
          aria-hidden
          className="pointer-events-none absolute inset-0 rounded-[20px]"
          style={{
            boxShadow: "inset 0 1px 0 rgba(16,185,129,0.15), inset 0 -1px 0 rgba(16,185,129,0.08)",
          }}
        />

        <input
          ref={fileInputRef}
          type="file"
          accept={canAttachImages ? SUPPORTED_ACCEPT : SUPPORTED_DOCUMENT_EXTENSIONS.join(",")}
          multiple
          className="hidden"
          onChange={(e) => {
            addFiles(e.target.files);
            e.target.value = "";
          }}
        />
        {/* The "+" menu: add files (the same picker either way; the label
            says what this model can take: photos and documents when the
            model has vision, documents alone otherwise, #492), then the
            commands it lists that this page offers. */}
        <PlusMenu
          menuHost={plusMenuHost}
          disabled={plusMenuDisabled}
          attachLabel={canAttachImages ? t("chat:plusMenu.attach") : t("chat:plusMenu.attachFiles")}
          attachHint={
            canAttachImages ? t("chat:plusMenu.attachHint") : t("chat:plusMenu.attachFilesHint")
          }
          attachDisabled={
            disabled || (images.length >= maxImages && attachments.length >= maxAttachments)
          }
          onAttach={() => fileInputRef.current?.click()}
          commands={plusMenuCommands(commands).filter((c) => !plusMenuHidden.includes(c.name))}
          onCommand={onCommand}
          placement={plusMenuPlacement}
          nextFocusRef={textareaRef}
        />

        <textarea
          ref={textareaRef}
          autoFocus={autoFocus}
          rows={1}
          placeholder={effectivePlaceholder}
          value={value}
          onChange={(e) => updateValue(e.target.value)}
          onKeyDown={handleKeyDown}
          // With commands the composer is a (multi-line) combobox whose popup
          // is the drop-up; without them (the Arena) a plain textbox.
          role={commands.length > 0 ? "combobox" : undefined}
          aria-expanded={commands.length > 0 ? menuOpen : undefined}
          aria-autocomplete={commands.length > 0 ? "list" : undefined}
          aria-controls={menuOpen ? listId : undefined}
          aria-activedescendant={highlighted ? optionId(highlighted.name) : undefined}
          onPaste={handlePaste}
          disabled={disabled}
          data-composer-input=""
          data-testid="composer-input"
          style={{ maxHeight: "160px" }}
          className={[
            "w-full bg-transparent px-3 md:px-4 py-3 md:py-4",
            "border-0 text-gray-100 placeholder-gray-300",
            "focus:outline-none focus:ring-0 focus:shadow-none",
            "disabled:opacity-50 resize-none overflow-y-auto",
            "text-[0.95rem] md:text-[1rem] leading-6",
          ].join(" ")}
        />

        <div className="pr-0 md:pr-2 flex items-center">
          {stopMode && (
            // While this conversation answers (or a card waits), this button
            // stops it and keeps the partial answer; Enter still sends (and
            // queues), unless sending waits.
            <button
              onClick={onStop}
              data-testid="composer-stop"
              className="inline-flex items-center justify-center p-2 text-white/70 hover:text-white transition"
              aria-label={effectiveStopLabel}
              title={effectiveStopLabel}
            >
              <Square className="w-5 h-5" fill="currentColor" />
            </button>
          )}
          {(!stopMode || sendBlockedReason) && (
            <span className="group/send relative inline-flex">
              <button
                onClick={handleSend}
                data-testid="composer-send"
                disabled={!canSend}
                aria-describedby={sendBlockedReason ? sendBlockedId : undefined}
                className={[
                  "inline-flex items-center justify-center",
                  "p-2",
                  "text-white/70 hover:text-white disabled:opacity-50 transition",
                ].join(" ")}
                aria-label={t("common:actions.send")}
              >
                <ArrowRight className="w-6 h-6" />
              </button>
              {sendBlockedReason && (
                <span
                  id={sendBlockedId}
                  role="tooltip"
                  data-testid="composer-send-blocked"
                  className="pointer-events-none absolute bottom-full right-0 mb-2 w-max max-w-[16rem] rounded-lg border border-amber-400/30 bg-[#1a1a1a] px-3 py-2 text-xs text-amber-100 opacity-0 shadow-xl transition-opacity group-hover/send:opacity-100"
                >
                  {sendBlockedReason}
                </span>
              )}
            </span>
          )}
        </div>
      </div>
    </div>
  );
}

// One composer per draft key: switching conversation remounts it, so its
// state (text, images, documents, drop-up) is the new conversation's own.
function QuestionInput(props) {
  return <QuestionInputBody key={props.draftKey ?? ""} {...props} />;
}

export default QuestionInput;

const questionInputPropTypes = {
  draftKey: PropTypes.oneOfType([PropTypes.string, PropTypes.number]),
  placeholder: PropTypes.string,
  autoFocus: PropTypes.bool,
  onSend: PropTypes.func.isRequired,
  onStop: PropTypes.func,
  answering: PropTypes.bool,
  stopLabel: PropTypes.string,
  disabled: PropTypes.bool,
  sendBlockedReason: PropTypes.string,
  plusMenuDisabled: PropTypes.bool,
  plusMenuHidden: PropTypes.arrayOf(PropTypes.string),
  plusMenuPlacement: PropTypes.oneOf(["above", "below"]),
  className: PropTypes.string,
  canAttachImages: PropTypes.bool,
  severalModels: PropTypes.bool,
  maxImages: PropTypes.number,
  maxAttachments: PropTypes.number,
  commands: PropTypes.arrayOf(
    PropTypes.shape({
      name: PropTypes.string.isRequired,
      args: PropTypes.arrayOf(PropTypes.string).isRequired,
    })
  ),
  onCommand: PropTypes.func,
  unavailableCommands: PropTypes.arrayOf(
    PropTypes.shape({
      name: PropTypes.string.isRequired,
      args: PropTypes.arrayOf(PropTypes.string).isRequired,
    })
  ),
  onUnavailableCommand: PropTypes.func,
  onRecallQueued: PropTypes.func,
};

QuestionInputBody.propTypes = questionInputPropTypes;
QuestionInput.propTypes = questionInputPropTypes;
