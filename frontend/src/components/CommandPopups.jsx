import React from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import ConfigPopup from "./modals/ConfigPopup";
import ConfigGlobalPopup from "./modals/ConfigGlobalPopup";
import ConfirmDialog from "./modals/ConfirmDialog";
import EffortPopup from "./modals/EffortPopup";
import ModelPopup from "./modals/ModelPopup";
import McpWindow from "./mcp/McpWindow";
import MemoryWindow from "./memory/MemoryWindow";
import { CONVERSATIONS_SHAPE } from "./permissions/ConversationPermissions";
import PermissionsWindow from "./permissions/PermissionsWindow";

// /config global, which the settings window's Save as defaults button runs,
// and /memory, which its Memory section's See button runs.
const CONFIG_GLOBAL = { name: "config", arg: "global" };
const MEMORY = { name: "memory", arg: null };

/**
 * The popups the slash commands open (#585), one at a time: `command` is the
 * `{ name, arg }` being run (from the composer, its "+" menu or the header's
 * settings icon), or null. Every popup reads and writes the conversation
 * through `settings` (the useConversationSettings owner); /model and the
 * settings window's Model section hand the picked model to the page
 * (`onPickModel`; the section is locked by `modelLocked`, and its Unload
 * button reads the loaded model again when `unloadRefreshKey` changes), and
 * /compact's confirmation hands the go-ahead to it (`onCompact`, on a
 * conversation only). In a conversation (`conversations`, `[{id}]`),
 * /permissions opens its permissions window, and the settings window shows its
 * Permissions section; `onPermissionsSettled(id)` reads the conversation again
 * when a mode change refused a waiting card, and `onModePicked(id, mode)`
 * hears each mode saved. /config's "Save as defaults" button runs /config
 * global through `onCommand` (the page's own command runner), unless
 * `saveDefaultsDisabled` (an answer is being written, a compaction runs);
 * without `onCommand` there is none.
 *
 * /mcp opens the window of the MCP servers (#543), and the settings window has
 * their section, on the draft too.
 * /memory opens the memory window of the page's one conversation. An
 * `ephemeral` conversation has no memory: the window says so, and the settings
 * window has no Memory section.
 *
 * The Arena's composer opens the same popups for every panel at once:
 * `settings` is then `useEveryPanelSettings`, and `conversations` theirs.
 */
export default function CommandPopups({
  command,
  onClose,
  onCommand,
  saveDefaultsDisabled = false,
  settings,
  model,
  models,
  onPickModel,
  modelLocked = false,
  modelAttention = false,
  unloadRefreshKey,
  onCompact,
  conversations = null,
  onPermissionsSettled,
  onModePicked,
  ephemeral = false,
}) {
  const { t } = useTranslation();
  const isOpen = (name, arg = null) => command?.name === name && (command.arg ?? null) === arg;
  const open = {
    config: isOpen("config"),
    configGlobal: isOpen("config", "global"),
    effort: isOpen("effort"),
    model: isOpen("model"),
    compact: isOpen("compact"),
    permissions: isOpen("permissions"),
    mcp: isOpen("mcp"),
    memory: isOpen("memory"),
  };
  return (
    <>
      <ConfigPopup
        isOpen={open.config}
        onClose={onClose}
        settings={settings}
        model={model}
        models={models}
        onPickModel={onPickModel}
        modelLocked={modelLocked}
        modelAttention={modelAttention}
        unloadRefreshKey={unloadRefreshKey}
        onSaveAsDefaults={onCommand && (() => onCommand(CONFIG_GLOBAL))}
        saveAsDefaultsDisabled={saveDefaultsDisabled}
        conversations={conversations}
        onPermissionsSettled={onPermissionsSettled}
        onModePicked={onModePicked}
        hasMemory={!ephemeral && !settings.everyPanel}
        onSeeNotes={onCommand && (() => onCommand(MEMORY))}
      />
      <ConfigGlobalPopup
        isOpen={open.configGlobal}
        onClose={onClose}
        settings={settings}
        model={model}
      />
      <EffortPopup isOpen={open.effort} onClose={onClose} settings={settings} />
      <ModelPopup
        isOpen={open.model}
        onClose={onClose}
        models={models}
        currentId={settings.values.llm_id}
        onPick={onPickModel}
        everyPanel={settings.everyPanel}
      />
      {conversations !== null && (
        <PermissionsWindow
          isOpen={open.permissions}
          onClose={onClose}
          conversations={conversations}
          onSettled={onPermissionsSettled}
          onModePicked={onModePicked}
        />
      )}
      {conversations !== null && (
        <McpWindow isOpen={open.mcp} onClose={onClose} conversations={conversations} />
      )}
      {conversations !== null && !settings.everyPanel && (
        <MemoryWindow
          isOpen={open.memory}
          onClose={onClose}
          conversationId={conversations[0].id}
          ephemeral={ephemeral}
        />
      )}
      {onCompact && (
        <ConfirmDialog
          testId="compact-dialog"
          isOpen={open.compact}
          title={t("chat:compactDialog.title")}
          message={t(settings.everyPanel ? "arena:everyPanel.compact" : "chat:compactDialog.body")}
          confirmLabel={t("chat:compactDialog.confirm")}
          onConfirm={() => {
            onClose();
            onCompact();
          }}
          onClose={onClose}
        />
      )}
    </>
  );
}

CommandPopups.propTypes = {
  command: PropTypes.shape({ name: PropTypes.string.isRequired, arg: PropTypes.string }),
  onClose: PropTypes.func.isRequired,
  onCommand: PropTypes.func,
  saveDefaultsDisabled: PropTypes.bool,
  settings: PropTypes.object.isRequired,
  model: PropTypes.object,
  models: PropTypes.array.isRequired,
  onPickModel: PropTypes.func.isRequired,
  modelLocked: PropTypes.bool,
  modelAttention: PropTypes.bool,
  unloadRefreshKey: PropTypes.oneOfType([PropTypes.string, PropTypes.number]),
  onCompact: PropTypes.func,
  conversations: CONVERSATIONS_SHAPE,
  onPermissionsSettled: PropTypes.func,
  onModePicked: PropTypes.func,
  ephemeral: PropTypes.bool,
};
