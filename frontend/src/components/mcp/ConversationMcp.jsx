import React, { useState } from "react";
import PropTypes from "prop-types";
import { Server } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { useTranslation } from "react-i18next";
import HelpTip from "../HelpTip";
import ToggleSwitch from "../ToggleSwitch";
import { CONVERSATIONS_SHAPE } from "../permissions/ConversationPermissions";
import apiClient from "../../services/api/client";
import useMcpServers from "../../shared/hooks/useMcpServers";
import { SETTINGS_PATH } from "../../utils/routes";
import {
  SERVERS_PATH,
  conversationServersPath,
  draftServers,
  mcpErrorText,
  mergedServers,
  orderedTools,
  serverState,
  withChoice,
} from "../../utils/mcp";

// What the Settings page reads to scroll to its External tools card.
export const SETTINGS_FOCUS_MCP = "mcp";

/** What a server's line says under its name: its state, or that this
 * conversation does the opposite of the Settings. */
function useServerLine() {
  const { t } = useTranslation();
  return (server) => {
    if (server.enabled !== undefined && server.enabled !== server.general) {
      return t(server.enabled ? "mcp:conversation.onHere" : "mcp:conversation.offHere");
    }
    return serverState(server).text;
  };
}

function Switch({ item, label, onChange, disabled }) {
  return (
    <ToggleSwitch
      checked={item.enabled === true}
      differs={item.enabled === undefined}
      onChange={onChange}
      label={label}
      disabled={disabled}
    />
  );
}

Switch.propTypes = {
  item: PropTypes.shape({ enabled: PropTypes.bool }).isRequired,
  label: PropTypes.string.isRequired,
  onChange: PropTypes.func.isRequired,
  disabled: PropTypes.bool,
};

/** The tools of a server under its row: those that are on, all of them on demand. */
function Tools({ server, onSwitch, busy }) {
  const { t } = useTranslation();
  const [all, setAll] = useState(false);
  const on = server.tools.filter((tool) => tool.enabled !== false);
  const shown = all ? orderedTools(server.tools) : on;
  return (
    <ul className="ml-4 flex flex-col">
      {shown.map((tool) => (
        <li
          key={tool.id}
          data-testid="conversation-mcp-tool"
          data-tool={tool.name}
          className="flex items-center justify-between gap-3 py-1.5"
        >
          <span className="min-w-0 break-all text-[13px] text-gray-200">{tool.name}</span>
          <Switch
            item={tool}
            label={tool.name}
            onChange={(enabled) => onSwitch({ tool_id: tool.id, enabled })}
            disabled={busy}
          />
        </li>
      ))}
      {server.tools.length > on.length && (
        <li>
          <button
            type="button"
            data-testid="conversation-mcp-all"
            onClick={() => setAll(!all)}
            className="py-1 text-[12px] text-gray-300 underline underline-offset-2 hover:text-white"
          >
            {all
              ? t("mcp:conversation.onlyOn")
              : t("mcp:conversation.all", { count: server.tools.length })}
          </button>
        </li>
      )}
    </ul>
  );
}

Tools.propTypes = {
  server: PropTypes.object.isRequired,
  onSwitch: PropTypes.func.isRequired,
  busy: PropTypes.bool,
};

/**
 * The MCP servers of a conversation (#543), each with its switch there, which
 * wins over the general one both ways. Shared by the conversation settings
 * window (`variant` "section": with its heading and the tools under each
 * server) and the window the mcp command opens ("window": the servers alone,
 * with Sign in for one that asks for it).
 *
 * `conversations` are the ones it is about: one, or every panel of the Arena,
 * whose switches change together (one they do not share stands in the middle).
 * Null for the new conversation's draft: it shows the general switches with the
 * draft's `choices` over them, and `onChoices` hears each change, which the
 * creation carries. `onNavigate` runs before the link leaves the page.
 */
export default function ConversationMcp({
  conversations,
  choices = [],
  onChoices,
  onNavigate,
  variant = "section",
}) {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const isDraft = conversations === null;
  const paths = isDraft
    ? [SERVERS_PATH]
    : conversations.map(({ id }) => conversationServersPath(id));
  const { lists, failed, run } = useMcpServers(paths);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState(null);
  const lineOf = useServerLine();
  const isWindow = variant === "window";

  const servers = lists && (isDraft ? draftServers(lists[0], choices) : mergedServers(lists));

  const act = async (request) => {
    setProblem(null);
    setBusy(true);
    try {
      return await run(request);
    } catch (error) {
      setProblem(mcpErrorText(error));
      return null;
    } finally {
      setBusy(false);
    }
  };
  const choose = (change) => {
    if (isDraft) onChoices(withChoice(choices, change));
    else act(() => Promise.all(paths.map((path) => apiClient.patch(path, change))));
  };
  const signIn = async (id) => {
    const answer = await act(() => apiClient.post(`${SERVERS_PATH}/${id}/sign-in`));
    // The window's handler hands it to the system's browser.
    if (answer?.address) window.open(answer.address, "_blank", "noopener");
  };

  const title = t("mcp:card.title");
  return (
    <section data-testid="conversation-mcp" aria-label={title}>
      {!isWindow && (
        <div className="mb-2 flex items-center gap-1.5">
          <span className="text-[0.72rem] uppercase tracking-wide font-semibold text-gray-300/80">
            {title}
          </span>
          <HelpTip
            label={t("chat:config.help", { field: title })}
            text={t("mcp:conversation.help")}
          />
        </div>
      )}
      {servers === null && failed && (
        <p role="alert" className="text-xs text-red-300/90">
          {t("mcp:errors.load")}
        </p>
      )}
      {servers?.length === 0 && (
        <p className="text-[13px] text-gray-400">{t("mcp:conversation.none")}</p>
      )}
      {servers?.length > 0 && (
        <ul
          className={
            isWindow
              ? "flex flex-col"
              : "max-h-72 overflow-y-auto custom-scroll rounded-xl border border-white/10 px-4 py-2"
          }
        >
          {servers.map((server) => (
            <li
              key={server.id}
              data-testid="conversation-mcp-server"
              data-server={server.name}
              className={isWindow ? "border-b border-white/10 py-3" : "py-1"}
            >
              <div
                className={`flex items-center justify-between gap-4 ${
                  server.state === "missing_program" ? "opacity-60" : ""
                }`}
              >
                <div className="flex min-w-0 items-center gap-3">
                  {isWindow && <Server className="h-4 w-4 shrink-0 text-gray-300" aria-hidden />}
                  <div className="min-w-0">
                    <div className="truncate text-[14px] text-gray-100">{server.name}</div>
                    <div className="text-[12px] text-gray-400">{lineOf(server)}</div>
                  </div>
                </div>
                {isWindow && server.state === "sign_in" ? (
                  <button
                    type="button"
                    data-testid="conversation-mcp-sign-in"
                    disabled={busy}
                    onClick={() => signIn(server.id)}
                    className="shrink-0 rounded-full bg-[var(--fit-good)] px-4 py-1.5 text-[13px] font-medium text-[#0f2f25] transition hover:brightness-110 disabled:opacity-40"
                  >
                    {t("mcp:server.signIn")}
                  </button>
                ) : (
                  <Switch
                    item={server}
                    label={server.name}
                    onChange={(enabled) => choose({ server_id: server.id, enabled })}
                    disabled={busy}
                  />
                )}
              </div>
              {!isWindow && server.enabled !== false && server.tools.length > 0 && (
                <Tools
                  server={server}
                  onSwitch={(change) => choose({ server_id: server.id, ...change })}
                  busy={busy}
                />
              )}
            </li>
          ))}
        </ul>
      )}
      {problem && (
        <p role="alert" className="mt-2 text-xs text-red-300/90">
          {problem}
        </p>
      )}
      <button
        type="button"
        data-testid="conversation-mcp-settings-link"
        // It leaves the window: never where the window puts the focus.
        data-dialog-close=""
        onClick={() => {
          onNavigate?.();
          navigate(SETTINGS_PATH, { state: { focus: SETTINGS_FOCUS_MCP } });
        }}
        className="mt-3 text-[13px] text-[var(--fit-good)] underline underline-offset-2 hover:text-emerald-200"
      >
        {t("mcp:conversation.manage")}
      </button>
    </section>
  );
}

ConversationMcp.propTypes = {
  conversations: CONVERSATIONS_SHAPE,
  choices: PropTypes.arrayOf(PropTypes.object),
  onChoices: PropTypes.func,
  onNavigate: PropTypes.func,
  variant: PropTypes.oneOf(["section", "window"]),
};
