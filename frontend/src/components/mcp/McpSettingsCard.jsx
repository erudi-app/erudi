import React, { forwardRef, useState } from "react";
import { Plug, Plus } from "lucide-react";
import { useTranslation } from "react-i18next";
import SettingsCard from "../SettingsCard";
import ConfirmDialog from "../modals/ConfirmDialog";
import apiClient from "../../services/api/client";
import useMcpServers from "../../shared/hooks/useMcpServers";
import { SERVERS_PATH, mcpErrorText } from "../../utils/mcp";
import ServerForm from "./ServerForm";
import ServerRow from "./ServerRow";

const NEW = "new";
const PATHS = [SERVERS_PATH];

/**
 * The Settings page's External tools card (#543): the MCP servers the user
 * connected, one row each that opens on its tools, the form that adds or
 * changes one, and a warning when a conversation starts with more tools than a
 * small model can choose among. One server is open at a time, and one form.
 */
const McpSettingsCard = forwardRef(function McpSettingsCard(_props, ref) {
  const { t } = useTranslation();
  const { lists, failed, run } = useMcpServers(PATHS);
  const body = lists?.[0] ?? null;
  const [open, setOpen] = useState(null);
  // The server being changed, `NEW`, or null.
  const [form, setForm] = useState(null);
  const [deleting, setDeleting] = useState(null);
  const [problem, setProblem] = useState(null);
  const [busy, setBusy] = useState(false);
  const servers = body?.servers ?? [];

  // The routes answer a change with the whole list.
  const listing = (request) => async () => [await request()];

  // A gesture on a row: its failure is said under the list.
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

  const add = async (fields) => {
    const before = new Set(servers.map((server) => server.id));
    const [answer] = await run(listing(() => apiClient.post(SERVERS_PATH, fields)));
    setForm(null);
    setOpen(answer.servers.find((server) => !before.has(server.id))?.id ?? null);
  };
  const change = async (id, fields) => {
    await run(listing(() => apiClient.patch(`${SERVERS_PATH}/${id}`, fields)));
    setForm(null);
  };
  const signIn = async (id) => {
    const answer = await act(() => apiClient.post(`${SERVERS_PATH}/${id}/sign-in`));
    // The window's handler hands it to the system's browser.
    if (answer?.address) window.open(answer.address, "_blank", "noopener");
  };

  const actionsOf = ({ id }) => {
    const path = `${SERVERS_PATH}/${id}`;
    return {
      switchServer: (enabled) => act(listing(() => apiClient.patch(path, { enabled }))),
      switchTool: (toolId, enabled) =>
        act(listing(() => apiClient.patch(`${path}/tools/${toolId}`, { enabled }))),
      signIn: () => signIn(id),
      retry: () => act(listing(() => apiClient.post(`${path}/retry`))),
      edit: () => setForm(id),
      askDelete: () => setDeleting(id),
    };
  };
  const forget = async () => {
    const id = deleting;
    setDeleting(null);
    await act(listing(() => apiClient.delete(`${SERVERS_PATH}/${id}`)));
  };

  return (
    <div ref={ref} data-testid="settings-mcp" className="scroll-mt-6">
      <SettingsCard
        icon={<Plug className="w-5 h-5 text-[var(--fit-good)]" />}
        title={t("mcp:card.title")}
        description={t("mcp:card.description")}
        control={
          <button
            type="button"
            data-testid="mcp-add"
            disabled={body === null || form === NEW}
            onClick={() => setForm(NEW)}
            className="flex items-center gap-2 whitespace-nowrap rounded-lg bg-[var(--fit-good)] px-3.5 py-1.5 text-[13px] font-medium text-[#0f2f25] transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Plus className="h-4 w-4" aria-hidden />
            {t("mcp:card.add")}
          </button>
        }
      >
        <div className="-ml-14 flex flex-col gap-4 empty:hidden">
          {body === null && failed && (
            <p role="alert" className="text-[12px] text-red-300/90">
              {t("mcp:errors.load")}
            </p>
          )}
          {body && body.active_tools > body.many_tools && (
            <p
              role="note"
              data-testid="mcp-many-tools"
              className="rounded-xl border border-amber-300/25 bg-amber-400/5 px-4 py-3 text-[12px] leading-relaxed text-amber-100"
            >
              {t("mcp:card.manyTools", { count: body.active_tools })}
            </p>
          )}
          {servers.length > 0 && (
            <ul className="rounded-xl border border-[var(--line)]">
              {servers.map((server) =>
                form === server.id ? (
                  <li key={server.id} className="border-b border-[var(--line)] p-3 last:border-b-0">
                    <ServerForm
                      server={server}
                      secretsLocation={body.secrets_location}
                      onSave={(fields) => change(server.id, fields)}
                      onCancel={() => setForm(null)}
                    />
                  </li>
                ) : (
                  <ServerRow
                    key={server.id}
                    server={server}
                    open={open === server.id}
                    onToggle={() => setOpen(open === server.id ? null : server.id)}
                    actions={actionsOf(server)}
                    busy={busy}
                  />
                )
              )}
            </ul>
          )}
          {problem && (
            <p role="alert" className="text-[12px] text-red-300/90">
              {problem}
            </p>
          )}
          {form === NEW && (
            <ServerForm
              secretsLocation={body.secrets_location}
              onSave={add}
              onCancel={() => setForm(null)}
            />
          )}
        </div>
      </SettingsCard>
      <ConfirmDialog
        testId="mcp-delete-dialog"
        isOpen={deleting !== null}
        danger
        title={t("mcp:server.deleteTitle", {
          name: servers.find((server) => server.id === deleting)?.name ?? "",
        })}
        message={t("mcp:server.deleteBody")}
        confirmLabel={t("mcp:server.delete")}
        onConfirm={forget}
        onClose={() => setDeleting(null)}
      />
    </div>
  );
});

export default McpSettingsCard;
