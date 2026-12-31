import React, { useState } from "react";
import PropTypes from "prop-types";
import { ChevronDown, ChevronRight, Globe, Pencil, RotateCw, Terminal, Trash2 } from "lucide-react";
import { useTranslation } from "react-i18next";
import Pager from "../Pager";
import ToggleSwitch from "../ToggleSwitch";
import { INSTALL_PAGES, orderedTools, serverProblem, serverState } from "../../utils/mcp";

const TOOLS_PER_PAGE = 5;

const ACTION =
  "flex items-center gap-1.5 text-[13px] text-[var(--ink-dim)] hover:text-[var(--ink)] transition-colors disabled:opacity-40";

/** The tools of a server, those that are on first, five a page. The order is
 * the one the row opened with: a tool never moves under the click that turns
 * it off. */
function ToolList({ server, onSwitch, busy }) {
  const { t } = useTranslation();
  const [page, setPage] = useState(0);
  const [order, setOrder] = useState(() => orderedTools(server.tools).map((tool) => tool.id));
  const byId = new Map(server.tools.map((tool) => [tool.id, tool]));
  // A listing that came since adds and removes tools: the others keep their place.
  const known = order.filter((id) => byId.has(id));
  const added = orderedTools(server.tools.filter((tool) => !order.includes(tool.id)));
  if (known.length !== order.length || added.length > 0) {
    setOrder([...known, ...added.map((tool) => tool.id)]);
  }
  const pages = Math.max(1, Math.ceil(known.length / TOOLS_PER_PAGE));
  const shown = Math.min(page, pages - 1);

  return (
    <div className="flex flex-col gap-2">
      <ul className="rounded-xl border border-[var(--line)]">
        {known
          .slice(shown * TOOLS_PER_PAGE, (shown + 1) * TOOLS_PER_PAGE)
          .map((id) => byId.get(id))
          .map((tool) => (
            <li
              key={tool.id}
              data-testid="mcp-tool"
              data-tool={tool.name}
              className="flex items-center justify-between gap-4 border-b border-[var(--line)] px-4 py-2.5 last:border-b-0"
            >
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-x-2.5 text-[13px] text-[var(--ink)]">
                  <span className="break-all">{tool.name}</span>
                  {tool.changed ? (
                    <button
                      type="button"
                      data-testid="mcp-tool-changed"
                      disabled={busy}
                      title={t("mcp:tools.changedHint")}
                      onClick={() => onSwitch(tool.id, true)}
                      className="text-[12px] text-amber-300 underline underline-offset-2 hover:text-amber-200"
                    >
                      {t("mcp:tools.changed")}
                    </button>
                  ) : (
                    tool.asks && (
                      <span className="text-[12px] text-amber-300/90">{t("mcp:tools.asks")}</span>
                    )
                  )}
                </div>
                {tool.description && (
                  <div className="line-clamp-2 text-[12px] text-[var(--ink-faint)]">
                    {tool.description}
                  </div>
                )}
              </div>
              <ToggleSwitch
                checked={tool.enabled}
                onChange={(next) => onSwitch(tool.id, next)}
                label={tool.name}
                disabled={busy}
              />
            </li>
          ))}
      </ul>
      {pages > 1 && (
        <div className="flex items-center gap-2 text-[12px] text-[var(--ink-faint)]">
          {t("mcp:tools.onFirst")}
          <Pager page={shown} count={pages} onChange={setPage} label={t("mcp:tools.label")} />
        </div>
      )}
    </div>
  );
}

ToolList.propTypes = {
  server: PropTypes.object.isRequired,
  onSwitch: PropTypes.func.isRequired,
  busy: PropTypes.bool,
};

/**
 * A server in the Settings card (#543): its name, where it is, how it stands;
 * opened, its switch, what to do when it is not connected (sign in, install
 * what is missing, try again), its tools with their switches, and Change and
 * Delete. Everything it does goes through `actions`.
 */
export default function ServerRow({ server, open, onToggle, actions, busy }) {
  const { t } = useTranslation();
  const Icon = server.kind === "online" ? Globe : Terminal;
  const Chevron = open ? ChevronDown : ChevronRight;
  const { tone, text } = serverState(server);
  const problem = serverProblem(server);
  const address = server.url ? `${server.url}${server.has_query ? "?…" : ""}` : server.command;
  const installPage = server.state === "missing_program" ? INSTALL_PAGES[server.detail] : null;
  const canRetry = ["failed", "missing_program", "key_refused"].includes(server.state);

  return (
    <li
      data-testid="mcp-server"
      data-server={server.name}
      data-state={server.state}
      className="border-b border-[var(--line)] last:border-b-0"
    >
      <button
        type="button"
        data-testid="mcp-server-toggle"
        aria-expanded={open}
        onClick={onToggle}
        className="flex w-full items-center gap-4 px-4 py-3.5 text-left transition-colors hover:bg-white/[0.02]"
      >
        <Icon className="h-4 w-4 shrink-0 text-[var(--ink-dim)]" aria-hidden />
        <span className="min-w-0 flex-1">
          <span className="block text-[14px] text-[var(--ink)]">
            {server.name}
            <span className="ml-2 text-[12px] text-[var(--ink-faint)]">
              {"· "}
              {t(`mcp:kinds.${server.kind}`)}
            </span>
          </span>
          <span data-private="" className="block truncate text-[12px] text-[var(--ink-faint)]">
            {address}
            {server.has_key && ` · ${t("mcp:keyStored")}`}
          </span>
        </span>
        <span
          data-testid="mcp-server-state"
          className={`shrink-0 text-[12px] ${tone === "calm" ? "text-[var(--ink-dim)]" : "text-amber-300"}`}
        >
          {text}
        </span>
        <Chevron className="h-4 w-4 shrink-0 text-[var(--ink-dim)]" aria-hidden />
      </button>
      {open && (
        <div className="flex flex-col gap-4 px-4 pb-4 sm:pl-12">
          <div className="flex items-center justify-between gap-4">
            <span className="text-[13px] text-[var(--ink)]">{t("mcp:server.switch")}</span>
            <ToggleSwitch
              checked={server.enabled}
              onChange={actions.switchServer}
              label={t("mcp:server.switchLabel", { name: server.name })}
              disabled={busy}
            />
          </div>
          {problem && (
            <div className="flex flex-col items-start gap-2.5 rounded-xl border border-amber-300/25 bg-amber-400/5 px-4 py-3 text-[12px] leading-relaxed text-amber-100">
              <p data-testid="mcp-server-problem">{problem}</p>
              {server.reason === "stopped" && server.detail && (
                <pre
                  data-private=""
                  className="max-h-28 w-full overflow-y-auto whitespace-pre-wrap break-words font-mono text-[11px] text-[var(--ink-dim)] custom-scroll"
                >
                  {server.detail}
                </pre>
              )}
              <div className="flex flex-wrap items-center gap-4">
                {server.state === "sign_in" && (
                  <button
                    type="button"
                    data-testid="mcp-sign-in"
                    disabled={busy}
                    onClick={actions.signIn}
                    className="rounded-lg bg-[var(--fit-good)] px-3 py-1.5 text-[13px] font-medium text-[#0f2f25] transition hover:brightness-110 disabled:opacity-40"
                  >
                    {t("mcp:server.signIn")}
                  </button>
                )}
                {installPage && (
                  <a
                    href={installPage}
                    target="_blank"
                    rel="noreferrer"
                    className="text-[13px] text-[var(--fit-good)] underline underline-offset-2"
                  >
                    {t("mcp:server.install", { program: server.detail })}
                  </a>
                )}
                {canRetry && (
                  <button
                    type="button"
                    data-testid="mcp-retry"
                    disabled={busy}
                    onClick={actions.retry}
                    className={ACTION}
                  >
                    <RotateCw className="h-3.5 w-3.5" aria-hidden />
                    {t("mcp:server.retry")}
                  </button>
                )}
              </div>
            </div>
          )}
          {server.tools.length > 0 && (
            <>
              <p className="text-[12px] leading-relaxed text-[var(--ink-faint)]">
                {t("mcp:tools.hint")}
              </p>
              <ToolList server={server} onSwitch={actions.switchTool} busy={busy} />
            </>
          )}
          {server.state === "ready" && server.tools.length === 0 && (
            <p className="text-[12px] text-[var(--ink-faint)]">{t("mcp:tools.none")}</p>
          )}
          <div className="flex items-center gap-5">
            <button
              type="button"
              data-testid="mcp-edit"
              disabled={busy}
              onClick={actions.edit}
              className={ACTION}
            >
              <Pencil className="h-3.5 w-3.5" aria-hidden />
              {t("mcp:server.edit")}
            </button>
            <button
              type="button"
              data-testid="mcp-delete"
              disabled={busy}
              onClick={actions.askDelete}
              className="flex items-center gap-1.5 text-[13px] text-red-300/90 transition-colors hover:text-red-200 disabled:opacity-40"
            >
              <Trash2 className="h-3.5 w-3.5" aria-hidden />
              {t("mcp:server.delete")}
            </button>
          </div>
        </div>
      )}
    </li>
  );
}

ServerRow.propTypes = {
  server: PropTypes.shape({
    name: PropTypes.string.isRequired,
    kind: PropTypes.string.isRequired,
    url: PropTypes.string,
    has_query: PropTypes.bool,
    command: PropTypes.string,
    has_key: PropTypes.bool,
    enabled: PropTypes.bool.isRequired,
    state: PropTypes.string.isRequired,
    reason: PropTypes.string,
    detail: PropTypes.string,
    tools: PropTypes.array.isRequired,
  }).isRequired,
  open: PropTypes.bool.isRequired,
  onToggle: PropTypes.func.isRequired,
  actions: PropTypes.objectOf(PropTypes.func).isRequired,
  busy: PropTypes.bool,
};
