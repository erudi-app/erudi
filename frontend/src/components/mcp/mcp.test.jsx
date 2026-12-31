// @vitest-environment jsdom
import React from "react";
import PropTypes from "prop-types";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import "../../i18n";
import McpSettingsCard from "./McpSettingsCard";
import McpWindow from "./McpWindow";
import ConversationMcp from "./ConversationMcp";
import { SETTINGS_PATH } from "../../utils/routes";

// The routes of the MCP servers as the backend answers them: a change comes back
// with the whole list, a server never waits.
const api = vi.hoisted(() => ({
  get: vi.fn(),
  post: vi.fn(),
  patch: vi.fn(),
  delete: vi.fn(),
}));
vi.mock("../../services/api/client", () => ({ default: api }));
const navigate = vi.hoisted(() => vi.fn());
vi.mock("react-router-dom", () => ({ useNavigate: () => navigate }));

const tool = (id, name, fields = {}) => ({
  id,
  name,
  description: `What ${name} does.`,
  enabled: true,
  asks: false,
  changed: false,
  ...fields,
});
const server = (id, name, fields = {}) => ({
  id,
  name,
  kind: "online",
  url: "https://mcp.example/mcp",
  has_query: false,
  command: null,
  env_names: [],
  has_key: false,
  enabled: true,
  state: "ready",
  reason: null,
  detail: null,
  tools: [],
  ...fields,
});
// What the API client throws: `reason` a string, `detail` a sentence.
const refusal = (status, type, reason) =>
  Object.assign(new Error("refused"), {
    status,
    reason,
    detail: "An English sentence.",
    data: { error: { type } },
  });

let servers;
let location;
const listing = () => ({
  servers: structuredClone(servers),
  active_tools: servers
    .filter((s) => s.enabled)
    .flatMap((s) => s.tools)
    .filter((t) => t.enabled).length,
  many_tools: 20,
  secrets_location: location,
});
// The conversations' own switches: { [conversation]: { "server" | "server/tool": bool } }.
let choices;
const conversationListing = (id) => ({
  servers: servers.map((s) => ({
    id: s.id,
    name: s.name,
    enabled: choices[id]?.[s.id] ?? s.enabled,
    general: s.enabled,
    state: s.state,
    reason: s.reason,
    detail: s.detail,
    tools: s.tools.map((t) => ({
      id: t.id,
      name: t.name,
      enabled: choices[id]?.[`${s.id}/${t.id}`] ?? t.enabled,
    })),
  })),
});
const conversationOf = (path) => path.match(/^\/mcp\/conversations\/(\w+)$/)?.[1];

beforeEach(() => {
  location = "system";
  choices = {};
  servers = [
    server(1, "GitHub", {
      has_key: true,
      tools: [
        tool(11, "get_issue"),
        tool(12, "delete_branch", { enabled: false, asks: true }),
        tool(13, "search"),
      ],
    }),
    server(2, "Notion", { state: "sign_in" }),
    server(3, "SQLite", {
      kind: "local",
      url: null,
      command: "uvx mcp-server-sqlite",
      env_names: ["DB_KEY"],
      state: "missing_program",
      reason: "missing_program",
      detail: "uv",
    }),
  ];
  api.get.mockImplementation(async (path) => {
    const conversation = conversationOf(path);
    return conversation ? conversationListing(conversation) : listing();
  });
  api.patch.mockImplementation(async (path, body) => {
    const conversation = conversationOf(path);
    if (conversation) {
      const own = (choices[conversation] ??= {});
      own[body.tool_id ? `${body.server_id}/${body.tool_id}` : body.server_id] = body.enabled;
      return conversationListing(conversation);
    }
    const [, id, toolId] = path.match(/^\/mcp\/servers\/(\d+)(?:\/tools\/(\d+))?$/);
    const found = servers.find((s) => s.id === Number(id));
    if (toolId) {
      const which = found.tools.find((t) => t.id === Number(toolId));
      Object.assign(which, { enabled: body.enabled, changed: false });
      if (body.enabled) found.enabled = true;
    } else {
      const { key, env, ...shown } = body;
      Object.assign(found, shown);
      if (key !== undefined) found.has_key = key !== "";
      if (env) found.env_names = Object.keys(env);
    }
    return listing();
  });
  api.post.mockImplementation(async (path, body) => {
    if (path.endsWith("/sign-in")) return { address: "https://auth.example/go" };
    if (path.endsWith("/retry")) return listing();
    servers.push(server(9, body.name, { kind: body.kind, state: "connecting" }));
    return listing();
  });
  api.delete.mockImplementation(async (path) => {
    servers = servers.filter((s) => `/mcp/servers/${s.id}` !== path);
    return listing();
  });
  vi.spyOn(window, "open").mockReturnValue(null);
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.clearAllMocks();
});

const settle = () => act(async () => {});
const row = (name) => screen.getAllByTestId("mcp-server").find((el) => el.dataset.server === name);
const openRow = async (name) => {
  await waitFor(() => row(name));
  fireEvent.click(within(row(name)).getByTestId("mcp-server-toggle"));
  return within(row(name));
};
const type = (testId, value) => fireEvent.change(screen.getByTestId(testId), { target: { value } });

describe("the Settings card", () => {
  it("lists each server, where it is and how it stands", async () => {
    render(<McpSettingsCard />);
    await waitFor(() => row("GitHub"));
    const state = (name) => within(row(name)).getByTestId("mcp-server-state").textContent;
    expect(state("GitHub")).toBe("Connected · 2 tools of 3");
    expect(row("GitHub").textContent).toContain("https://mcp.example/mcp · key stored");
    expect(state("Notion")).toBe("Sign-in needed");
    expect(state("SQLite")).toBe("uv not found");
    expect(row("SQLite").textContent).toContain("uvx mcp-server-sqlite");
  });

  it("shows that an address has a hidden part, never the part", async () => {
    servers = [server(1, "Tavily", { has_query: true })];
    render(<McpSettingsCard />);
    await waitFor(() => row("Tavily"));
    expect(row("Tavily").textContent).toContain("https://mcp.example/mcp?…");
  });

  it("opens on the tools, those on first, and says which one asks", async () => {
    render(<McpSettingsCard />);
    const github = await openRow("GitHub");
    const tools = github.getAllByTestId("mcp-tool");
    expect(tools.map((el) => el.dataset.tool)).toEqual(["get_issue", "search", "delete_branch"]);
    expect(tools[2].textContent).toContain("asks for your approval");
    expect(tools[0].textContent).not.toContain("asks for your approval");
  });

  it("switches a tool without moving it under the pointer", async () => {
    render(<McpSettingsCard />);
    const github = await openRow("GitHub");
    fireEvent.click(github.getByRole("switch", { name: "get_issue" }));
    await waitFor(() =>
      expect(github.getByRole("switch", { name: "get_issue" }).ariaChecked).toBe("false")
    );
    expect(api.patch).toHaveBeenCalledWith("/mcp/servers/1/tools/11", { enabled: false });
    expect(github.getAllByTestId("mcp-tool")[0].dataset.tool).toBe("get_issue");
  });

  it("pages a long list", async () => {
    servers[0].tools = Array.from({ length: 12 }, (_, i) => tool(100 + i, `tool_${10 + i}`));
    render(<McpSettingsCard />);
    const github = await openRow("GitHub");
    expect(github.getAllByTestId("mcp-tool")).toHaveLength(5);
    fireEvent.click(github.getByTestId("pager-next"));
    fireEvent.click(github.getByTestId("pager-next"));
    expect(github.getAllByTestId("mcp-tool").map((el) => el.dataset.tool)).toEqual([
      "tool_20",
      "tool_21",
    ]);
  });

  it("has a tool whose definition changed confirmed", async () => {
    Object.assign(servers[0].tools[0], { changed: true, asks: true });
    render(<McpSettingsCard />);
    const github = await openRow("GitHub");
    fireEvent.click(github.getByTestId("mcp-tool-changed"));
    await waitFor(() => expect(github.queryByTestId("mcp-tool-changed")).toBeNull());
    expect(api.patch).toHaveBeenCalledWith("/mcp/servers/1/tools/11", { enabled: true });
  });

  it("warns past twenty tools, and not before", async () => {
    servers[0].tools = Array.from({ length: 20 }, (_, i) => tool(100 + i, `t${i}`));
    const { unmount } = render(<McpSettingsCard />);
    await waitFor(() => row("GitHub"));
    expect(screen.queryByTestId("mcp-many-tools")).toBeNull();
    unmount();
    servers[0].tools.push(tool(200, "one_more"));
    render(<McpSettingsCard />);
    expect((await screen.findByTestId("mcp-many-tools")).textContent).toContain("21 tools are on");
  });

  it("opens the browser to sign in", async () => {
    render(<McpSettingsCard />);
    const notion = await openRow("Notion");
    fireEvent.click(notion.getByTestId("mcp-sign-in"));
    await waitFor(() =>
      expect(window.open).toHaveBeenCalledWith("https://auth.example/go", "_blank", "noopener")
    );
  });

  it("says why a sign-in could not start", async () => {
    api.post.mockRejectedValueOnce(refusal(409, "STATE_CONFLICT", "registration_refused"));
    render(<McpSettingsCard />);
    const notion = await openRow("Notion");
    fireEvent.click(notion.getByTestId("mcp-sign-in"));
    expect((await screen.findByRole("alert")).textContent).toContain("Create a key");
    expect(window.open).not.toHaveBeenCalled();
  });

  it("names what is missing, where to get it, and tries again", async () => {
    render(<McpSettingsCard />);
    const sqlite = await openRow("SQLite");
    expect(sqlite.getByTestId("mcp-server-problem").textContent).toContain("needs uv");
    expect(sqlite.getByRole("link", { name: "Install uv" }).href).toContain("docs.astral.sh/uv");
    fireEvent.click(sqlite.getByTestId("mcp-retry"));
    await waitFor(() => expect(api.post).toHaveBeenCalledWith("/mcp/servers/3/retry"));
  });

  it("shows the last words of a program that stopped", async () => {
    Object.assign(servers[2], { state: "failed", reason: "stopped", detail: "no such table" });
    render(<McpSettingsCard />);
    const sqlite = await openRow("SQLite");
    expect(sqlite.getByText("no such table")).toBeTruthy();
  });

  it("deletes once confirmed", async () => {
    render(<McpSettingsCard />);
    const github = await openRow("GitHub");
    fireEvent.click(github.getByTestId("mcp-delete"));
    expect(api.delete).not.toHaveBeenCalled();
    fireEvent.click(await screen.findByTestId("mcp-delete-dialog-confirm"));
    await waitFor(() => expect(screen.getAllByTestId("mcp-server")).toHaveLength(2));
  });

  it("follows a server that connects, then reads less often", async () => {
    vi.useFakeTimers();
    servers = [server(1, "GitHub", { state: "connecting" })];
    render(<McpSettingsCard />);
    await settle();
    expect(row("GitHub").dataset.state).toBe("connecting");
    servers[0].state = "ready";
    await act(() => vi.advanceTimersByTimeAsync(1000));
    expect(row("GitHub").dataset.state).toBe("ready");
    const reads = api.get.mock.calls.length;
    await act(() => vi.advanceTimersByTimeAsync(4000));
    expect(api.get.mock.calls.length).toBe(reads);
    await act(() => vi.advanceTimersByTimeAsync(1000));
    expect(api.get.mock.calls.length).toBe(reads + 1);
  });

  it("stops reading once it is gone", async () => {
    vi.useFakeTimers();
    const { unmount } = render(<McpSettingsCard />);
    await settle();
    unmount();
    const reads = api.get.mock.calls.length;
    await act(() => vi.advanceTimersByTimeAsync(20000));
    expect(api.get.mock.calls.length).toBe(reads);
  });

  it("drops a read that a change overtook", async () => {
    vi.useFakeTimers();
    render(<McpSettingsCard />);
    await settle();
    fireEvent.click(within(row("GitHub")).getByTestId("mcp-server-toggle"));
    // The next read leaves before the change and lands after it.
    let land;
    const stale = listing();
    api.get.mockImplementationOnce(() => new Promise((resolve) => (land = () => resolve(stale))));
    await act(() => vi.advanceTimersByTimeAsync(5000));
    fireEvent.click(screen.getByRole("switch", { name: "get_issue" }));
    await settle();
    await act(async () => land());
    expect(screen.getByRole("switch", { name: "get_issue" }).ariaChecked).toBe("false");
  });

  it("says when the list cannot be read", async () => {
    api.get.mockRejectedValue(refusal(500));
    render(<McpSettingsCard />);
    expect((await screen.findByRole("alert")).textContent).toBe("The servers could not be read.");
    expect(screen.getByTestId("mcp-add").disabled).toBe(true);
  });
});

describe("the form", () => {
  const openForm = async () => {
    render(<McpSettingsCard />);
    await waitFor(() => row("GitHub"));
    fireEvent.click(screen.getByTestId("mcp-add"));
  };

  it("adds an online server, opened on its state", async () => {
    await openForm();
    expect(screen.getByTestId("mcp-save").disabled).toBe(true);
    type("mcp-name", " Linear ");
    type("mcp-url", "https://mcp.linear.app/mcp");
    type("mcp-key", "secret");
    expect(screen.getByTestId("mcp-key").type).toBe("password");
    fireEvent.click(screen.getByTestId("mcp-save"));
    await waitFor(() => row("Linear"));
    expect(api.post).toHaveBeenCalledWith("/mcp/servers", {
      name: "Linear",
      kind: "online",
      url: "https://mcp.linear.app/mcp",
      key: "secret",
    });
    expect(screen.queryByTestId("mcp-form")).toBeNull();
    expect(within(row("Linear")).getByTestId("mcp-server-toggle").ariaExpanded).toBe("true");
  });

  it("warns that a local server reaches the files, and sends its variables", async () => {
    await openForm();
    fireEvent.click(screen.getByTestId("mcp-kind-local"));
    expect(screen.getByTestId("mcp-form").textContent).toContain("it can reach your files");
    type("mcp-name", "SQL");
    type("mcp-command", "uvx server");
    type("mcp-variables", "A=1\n\nB = x=y ");
    fireEvent.click(screen.getByTestId("mcp-save"));
    await waitFor(() => row("SQL"));
    expect(api.post).toHaveBeenCalledWith("/mcp/servers", {
      name: "SQL",
      kind: "local",
      command: "uvx server",
      env: { A: "1", B: "x=y" },
    });
  });

  it.each(["no value", "A B=1", "NAME_ALONE"])("refuses the variable line %j", async (line) => {
    await openForm();
    fireEvent.click(screen.getByTestId("mcp-kind-local"));
    type("mcp-name", "SQL");
    type("mcp-command", "uvx server");
    type("mcp-variables", line);
    fireEvent.click(screen.getByTestId("mcp-save"));
    expect((await screen.findByRole("alert")).textContent).toContain("NAME=value");
    expect(api.post).not.toHaveBeenCalled();
  });

  it.each([
    ["MCP_ADDRESS_REFUSED", "insecure", "Use https"],
    ["STATE_CONFLICT", "name_taken", "already has this name"],
    ["SECRET_STORE_LOCKED", undefined, "is locked"],
    ["OTHER", undefined, "Try again"],
  ])("keeps what was typed when %s %s refuses it", async (code, reason, said) => {
    api.post.mockRejectedValueOnce(refusal(422, code, reason));
    await openForm();
    type("mcp-name", "X");
    type("mcp-url", "http://x.example");
    fireEvent.click(screen.getByTestId("mcp-save"));
    expect((await screen.findByRole("alert")).textContent).toContain(said);
    expect(screen.getByTestId("mcp-url").value).toBe("http://x.example");
    expect(screen.getByTestId("mcp-save").disabled).toBe(false);
  });

  it("says where the keys go", async () => {
    location = "file";
    await openForm();
    expect(screen.getByTestId("mcp-form").textContent).toContain("only your account can read");
  });

  it("changes a server without ever showing or sending the key it keeps", async () => {
    render(<McpSettingsCard />);
    const github = await openRow("GitHub");
    fireEvent.click(github.getByTestId("mcp-edit"));
    expect(screen.queryByTestId("mcp-kind-local")).toBeNull();
    expect(screen.getByTestId("mcp-key").value).toBe("");
    type("mcp-name", "Hub");
    fireEvent.click(screen.getByTestId("mcp-save"));
    await waitFor(() => row("Hub"));
    expect(api.patch).toHaveBeenCalledWith("/mcp/servers/1", {
      name: "Hub",
      url: "https://mcp.example/mcp",
    });
  });

  it("asks for the key again when the address changes", async () => {
    render(<McpSettingsCard />);
    const github = await openRow("GitHub");
    fireEvent.click(github.getByTestId("mcp-edit"));
    expect(screen.getByTestId("mcp-key").placeholder).toBe("Kept as it is");
    expect(screen.queryByTestId("mcp-moved")).toBeNull();
    type("mcp-url", "https://other.example/mcp");
    expect(screen.getByTestId("mcp-key").placeholder).toBe("");
    expect(screen.queryByTestId("mcp-remove-key")).toBeNull();
    expect(screen.getByTestId("mcp-moved").textContent).toContain("another server");
  });

  it.each(["?token=new", "#top"])("knows the same address followed by %s", async (more) => {
    render(<McpSettingsCard />);
    const github = await openRow("GitHub");
    fireEvent.click(github.getByTestId("mcp-edit"));
    type("mcp-url", `https://mcp.example/mcp${more}`);
    expect(screen.queryByTestId("mcp-moved")).toBeNull();
    expect(screen.getByTestId("mcp-key").placeholder).toBe("Kept as it is");
  });

  it("asks for the variables again when the command changes", async () => {
    render(<McpSettingsCard />);
    const sqlite = await openRow("SQLite");
    fireEvent.click(sqlite.getByTestId("mcp-edit"));
    expect(screen.getByTestId("mcp-form").textContent).toContain("A name alone keeps");
    type("mcp-command", " uvx mcp-server-sqlite ");
    expect(screen.queryByTestId("mcp-moved")).toBeNull();
    type("mcp-command", "uvx other");
    expect(screen.getByTestId("mcp-moved").textContent).toContain("another program");
    expect(screen.getByTestId("mcp-form").textContent).not.toContain("A name alone keeps");
    fireEvent.click(screen.getByTestId("mcp-save"));
    expect((await screen.findByRole("alert")).textContent).toContain("NAME=value");
    expect(api.patch).not.toHaveBeenCalled();
    type("mcp-variables", "DB_KEY=2");
    fireEvent.click(screen.getByTestId("mcp-save"));
    await waitFor(() =>
      expect(api.patch.mock.calls[0]?.[1]).toEqual({
        name: "SQLite",
        command: "uvx other",
        env: { DB_KEY: "2" },
      })
    );
  });

  it("removes a key when asked", async () => {
    render(<McpSettingsCard />);
    const github = await openRow("GitHub");
    fireEvent.click(github.getByTestId("mcp-edit"));
    fireEvent.click(screen.getByTestId("mcp-remove-key"));
    fireEvent.click(screen.getByTestId("mcp-save"));
    await waitFor(() => expect(api.patch.mock.calls[0]?.[1].key).toBe(""));
  });

  it("keeps the value of a variable whose name alone is left", async () => {
    render(<McpSettingsCard />);
    const sqlite = await openRow("SQLite");
    fireEvent.click(sqlite.getByTestId("mcp-edit"));
    expect(screen.getByTestId("mcp-variables").value).toBe("DB_KEY");
    type("mcp-variables", "DB_KEY\nOTHER=2");
    fireEvent.click(screen.getByTestId("mcp-save"));
    await waitFor(() =>
      expect(api.patch.mock.calls[0]?.[1].env).toEqual({ DB_KEY: null, OTHER: "2" })
    );
  });
});

describe("a conversation's section", () => {
  const one = [{ id: 7 }];
  const line = (name) =>
    screen.getAllByTestId("conversation-mcp-server").find((el) => el.dataset.server === name);
  const checked = (name) => screen.getByRole("switch", { name }).ariaChecked;

  it("shows the tools that are on, and all of them on demand", async () => {
    render(<ConversationMcp conversations={one} />);
    await waitFor(() => line("GitHub"));
    const shown = () => screen.getAllByTestId("conversation-mcp-tool").map((el) => el.dataset.tool);
    expect(shown()).toEqual(["get_issue", "search"]);
    fireEvent.click(screen.getByTestId("conversation-mcp-all"));
    expect(shown()).toEqual(["get_issue", "search", "delete_branch"]);
  });

  it("goes against the Settings, both ways, and says so", async () => {
    servers[1].enabled = false;
    render(<ConversationMcp conversations={one} />);
    await waitFor(() => line("GitHub"));
    fireEvent.click(screen.getByRole("switch", { name: "GitHub" }));
    await waitFor(() => expect(checked("GitHub")).toBe("false"));
    expect(line("GitHub").textContent).toContain("on in Settings, off here");
    fireEvent.click(screen.getByRole("switch", { name: "Notion" }));
    await waitFor(() => expect(line("Notion").textContent).toContain("off in Settings, on here"));
    expect(api.patch).toHaveBeenCalledWith("/mcp/conversations/7", {
      server_id: 2,
      enabled: true,
    });
    // Nothing of the Settings moved.
    expect(servers.map((s) => s.enabled)).toEqual([true, false, true]);
  });

  it("changes every panel of the Arena at once, and shows where they differ", async () => {
    choices = { a: { "1/11": false }, b: {} };
    render(<ConversationMcp conversations={[{ id: "a" }, { id: "b" }]} />);
    await waitFor(() => line("GitHub"));
    const mixed = screen.getByRole("checkbox", { name: "get_issue" });
    expect(mixed.ariaChecked).toBe("mixed");
    fireEvent.click(mixed);
    await waitFor(() => expect(checked("get_issue")).toBe("true"));
    expect(choices).toEqual({ a: { "1/11": true }, b: { "1/11": true } });
  });

  function Draft({ heard }) {
    const [own, setOwn] = React.useState([]);
    heard.current = own;
    return <ConversationMcp conversations={null} choices={own} onChoices={setOwn} />;
  }
  Draft.propTypes = { heard: PropTypes.object.isRequired };

  it("keeps the switches of a draft for its creation", async () => {
    servers[0].enabled = false;
    const heard = { current: null };
    render(<Draft heard={heard} />);
    await waitFor(() => line("GitHub"));
    expect(checked("GitHub")).toBe("false");
    fireEvent.click(screen.getByRole("switch", { name: "GitHub" }));
    fireEvent.click(await screen.findByRole("switch", { name: "search" }));
    expect(heard.current).toEqual([
      { server_id: 1, tool_id: null, enabled: true },
      { server_id: 1, tool_id: 13, enabled: false },
    ]);
    expect(api.patch).not.toHaveBeenCalled();
  });

  it("leads to the Settings card, the window closed first", async () => {
    const left = vi.fn();
    render(<ConversationMcp conversations={one} onNavigate={left} />);
    fireEvent.click(screen.getByTestId("conversation-mcp-settings-link"));
    expect(left).toHaveBeenCalled();
    expect(navigate).toHaveBeenCalledWith(SETTINGS_PATH, { state: { focus: "mcp" } });
  });

  it("says a change that was refused, and keeps the switch", async () => {
    api.patch.mockRejectedValueOnce(refusal(500));
    render(<ConversationMcp conversations={one} />);
    await waitFor(() => line("GitHub"));
    fireEvent.click(screen.getByRole("switch", { name: "GitHub" }));
    expect((await screen.findByRole("alert")).textContent).toContain("Try again");
    expect(checked("GitHub")).toBe("true");
  });
});

describe("the mcp command's window", () => {
  it("lists the servers alone, with Sign in for the one that asks", async () => {
    render(<McpWindow isOpen onClose={() => {}} conversations={[{ id: 7 }]} />);
    const dialog = await screen.findByRole("dialog", { name: "External tools" });
    await within(dialog).findByText("GitHub");
    expect(within(dialog).queryAllByTestId("conversation-mcp-tool")).toEqual([]);
    expect(within(dialog).queryByRole("switch", { name: "Notion" })).toBeNull();
    fireEvent.click(within(dialog).getByTestId("conversation-mcp-sign-in"));
    await waitFor(() => expect(window.open).toHaveBeenCalled());
  });

  it("opens with the focus on its close button, not on the way out to the Settings", async () => {
    render(<McpWindow isOpen onClose={() => {}} conversations={[{ id: 7 }]} />);
    await waitFor(() => expect(document.activeElement.getAttribute("aria-label")).toBe("Close"));
  });

  it("says when there is none", async () => {
    servers = [];
    render(<McpWindow isOpen onClose={() => {}} conversations={[{ id: 7 }]} />);
    expect(await screen.findByText("No server is connected.")).toBeTruthy();
  });
});
