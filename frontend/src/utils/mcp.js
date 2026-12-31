import i18n from "../i18n";

// The MCP servers as the interface shows them (#543). The backend sends codes
// (a state, a reason) and never a key: the words are looked up here at call
// time (docs/i18n.md rule 4).

export const SERVERS_PATH = "/mcp/servers";
export const conversationServersPath = (id) => `/mcp/conversations/${id}`;

/** How long between two reads while a server connects, and otherwise. */
export const CONNECTING_POLL_MS = 1000;
export const SETTLED_POLL_MS = 5000;

/** What the user installs a missing program from, by the name it is given. */
export const INSTALL_PAGES = Object.freeze({
  uv: "https://docs.astral.sh/uv/getting-started/installation/",
  "Node.js": "https://nodejs.org/",
  Docker: "https://docs.docker.com/get-started/get-docker/",
  Deno: "https://docs.deno.com/runtime/getting_started/installation/",
  Bun: "https://bun.sh/docs/installation",
});

const has = (key) => i18n.exists(`mcp:${key}`);

/** The state of a server in a few words, and whether it needs the user. */
export function serverState(server) {
  const { state, detail } = server;
  if (state === "ready") {
    const on = server.tools.filter((tool) => tool.enabled).length;
    return {
      tone: "calm",
      text: i18n.t("mcp:state.ready", { count: on, on, total: server.tools.length }),
    };
  }
  const calm = state === "off" || state === "connecting";
  return {
    tone: calm ? "calm" : "attention",
    text: i18n.t(`mcp:state.${state}`, { program: detail }),
  };
}

/** The sentence that explains a server that is not connected, or null. */
export function serverProblem({ state, reason, detail }) {
  if (state === "missing_program")
    return i18n.t("mcp:reasons.missing_program", { program: detail });
  if (reason && has(`reasons.${reason}`)) return i18n.t(`mcp:reasons.${reason}`);
  return has(`reasons.${state}`) ? i18n.t(`mcp:reasons.${state}`) : null;
}

/** What a refused save, sign-in or deletion says. */
export function mcpErrorText(error) {
  const code = error?.data?.error?.type;
  const reason = error?.reason;
  for (const key of [`errors.${reason}`, `reasons.${reason}`, `errors.${code}`]) {
    if (has(key)) return i18n.t(`mcp:${key}`);
  }
  return i18n.t("mcp:errors.failed");
}

/** `NAME=value` lines as `{NAME: value}`; null for a line that is not one. */
export function parseVariables(text) {
  const found = {};
  for (const line of text.split(/\r?\n/)) {
    if (!line.trim()) continue;
    const at = line.indexOf("=");
    const name = (at < 0 ? line : line.slice(0, at)).trim();
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(name)) return null;
    // A name alone keeps the value already stored.
    found[name] = at < 0 ? null : line.slice(at + 1).trim();
  }
  return found;
}

/** The tools a screen lists: those that are on first, then by name. */
export function orderedTools(tools) {
  return [...tools].sort(
    (a, b) => Number(b.enabled) - Number(a.enabled) || a.name.localeCompare(b.name)
  );
}

/** One value when they all agree, undefined when they differ. */
const shared = (values) => (values.every((v) => v === values[0]) ? values[0] : undefined);

/**
 * The servers of one or several conversations as one list: a switch the
 * conversations do not share is `undefined`.
 */
export function mergedServers(lists) {
  const [first, ...others] = lists;
  return first.servers.map((server) => {
    const same = [server, ...others.map((l) => l.servers.find((s) => s.id === server.id))].filter(
      Boolean
    );
    return {
      ...server,
      enabled: shared(same.map((s) => s.enabled)),
      tools: server.tools.map((tool) => ({
        ...tool,
        enabled: shared(same.map((s) => s.tools.find((t) => t.id === tool.id)?.enabled)),
      })),
    };
  });
}

const isChoiceOf = (serverId, toolId) => (choice) =>
  choice.server_id === serverId && (choice.tool_id ?? null) === toolId;

/** The servers a new conversation starts with: the general switches, and the
 * draft's own `choices` over them. */
export function draftServers(list, choices) {
  const chosen = (serverId, toolId, general) =>
    choices.find(isChoiceOf(serverId, toolId))?.enabled ?? general;
  return list.servers.map((server) => ({
    ...server,
    general: server.enabled,
    enabled: chosen(server.id, null, server.enabled),
    tools: server.tools.map((tool) => ({
      ...tool,
      enabled: chosen(server.id, tool.id, tool.enabled),
    })),
  }));
}

/** The draft's choices after one more: a tool turned on turns its server on. */
export function withChoice(choices, { server_id, tool_id = null, enabled }) {
  const put = (list, toolId) => [
    ...list.filter((choice) => !isChoiceOf(server_id, toolId)(choice)),
    { server_id, tool_id: toolId, enabled },
  ];
  const next = put(choices, tool_id);
  return tool_id !== null && enabled ? put(next, null) : next;
}
