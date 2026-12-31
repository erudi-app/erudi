/**
 * mcp: the MCP servers a user connects (QA-SCENARIOS.md, "External tools (MCP)";
 * the CH-M scenarios of the `mcp` capability in
 * backend/tests/quality/coverage.json). The servers are the double
 * (`tools/inference-mock/mcp_server.py`), real processes the app starts from the
 * form's command line, or one this spec starts and the app reaches by its
 * address. The mock model calls a tool with the user's own words as its text
 * arguments (`[MOCK:tool=items_get_item]`), and `[MOCK:echo-history]` answers
 * with the request itself.
 *
 * - The form says that a local server reaches the files; the server connects, its
 *   tools that only read are on, the others off (CH-M1);
 * - a tool that only reads runs without a card (CH-M2);
 * - one the server declares destructive asks, in its server's words; refused
 *   nothing runs, allowed it runs once (CH-M3);
 * - off in the conversation (/mcp), the model is told nothing of the server, and
 *   another conversation still is; off in the Settings, no conversation is (CH-M4);
 * - a program that is not there is named, and one that stops says why; the
 *   conversation answers all the same and says what it went without (CH-M5);
 * - an online server refuses a wrong key and takes the right one, which is in no
 *   log and never shown again (CH-M6).
 *
 * As in shell.spec.js, the turns run on a Knowledge Base assistant: a tool step
 * needs a turn that carries tools on the fixture model's verified wire. The
 * sign-in (OAuth) opens the system's browser, which a runner must not: the
 * backend's tests/test_mcp_connection.py plays it whole.
 */
import { spawn } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import path from "node:path";
import { sendFromComposer, startConversation } from "./helpers/conversation";
import { offeredIn } from "./helpers/echo";
import { localeText, windowLanguage } from "./helpers/locales";
import { pollUntil } from "./helpers/poll";
import { provisionKnowledgeBaseAssistant, provisionModel } from "./helpers/provision";
import { expect, test } from "./fixtures";

test.describe.configure({ mode: "serial" });

const WAITING_FOR_APPROVAL = "[Waiting for the user's approval.]";
const SAYS = "read an item before you change it";
const KEY = "e2e-mcp-good-key";

let assistant = null;
let conversationId = null;
let onlineServer = null;

const quoted = (words) => words.map((word) => `"${word}"`).join(" ");
const callsFile = (e2e) => path.join(e2e.dataRoot, "e2e-mcp", "calls.ndjson");
const callsOf = (e2e, tool) =>
  fs.existsSync(callsFile(e2e))
    ? fs
        .readFileSync(callsFile(e2e), "utf8")
        .split("\n")
        .filter(Boolean)
        .map((line) => JSON.parse(line))
        .filter((call) => call.tool === tool)
    : [];

/** The answer to the last question of `id`, once stored and no card waits. */
async function lastAnswer(api, id, question) {
  return pollUntil(
    async () => {
      const { messages, pending_approval: pending } = await api.get(`/conversations/${id}`);
      const last = messages.at(-1);
      const settled =
        last?.sender === "llm" &&
        messages.at(-2)?.content === question &&
        !last.content.includes(WAITING_FOR_APPROVAL);
      return settled && !pending ? last.content : null;
    },
    { timeoutMs: 30_000, what: `the stored answer to ${JSON.stringify(question)}` }
  );
}

/** Whether the model is given the Items server in conversation `id`, or in a new
 * one: its tools, and its words in the system prompt. */
async function givenItems(page, api, id = null) {
  const question = `What can you use? ${Math.random()} [MOCK:echo-history]`;
  let asked = id;
  if (asked === null) asked = await startConversation(page, assistant.id, question);
  else await sendFromComposer(page, question);
  const { tools, system } = offeredIn(await lastAnswer(api, asked, question));
  return {
    tools: tools.some((name) => name.startsWith("items_")),
    words: system.includes(SAYS),
  };
}
const GIVEN = { tools: true, words: true };
const NOT_GIVEN = { tools: false, words: false };

async function openSettings(page) {
  await page.evaluate(() => {
    window.location.hash = "#/erudi/settings";
  });
  const card = page.getByTestId("settings-mcp");
  await expect(card).toBeVisible();
  return card;
}

const serverRow = (card, name) => card.locator(`[data-testid="mcp-server"][data-server="${name}"]`);

test("an assistant whose conversations use external tools", async ({ api, e2e }) => {
  const model = await provisionModel(api);
  const source = path.join(e2e.dataRoot, "e2e-mcp");
  fs.mkdirSync(source, { recursive: true });
  const document = path.join(source, "mcp-notes.txt");
  fs.writeFileSync(document, "The items are on a server.\n");
  assistant = await provisionKnowledgeBaseAssistant(api, model, {
    name: "Items Notes",
    paths: [document],
  });
});

test("a local server is added with its warning, and only reads at first (CH-M1)", async ({
  appPage,
  e2e,
}) => {
  const card = await openSettings(appPage);
  await card.getByTestId("mcp-add").click();
  await card.getByTestId("mcp-kind-local").click();
  const lang = await windowLanguage(appPage);
  await expect(card.getByTestId("mcp-form")).toContainText(localeText(lang, "mcp:form.localHint"));
  await card.getByTestId("mcp-name").fill("Items");
  await card
    .getByTestId("mcp-command")
    .fill(
      quoted([
        ...e2e.mcpServer,
        "--calls",
        callsFile(e2e),
        "--only",
        "get_item,create_item,delete_item",
      ])
    );
  await card.getByTestId("mcp-save").click();
  const row = serverRow(card, "Items");
  await expect(row).toHaveAttribute("data-state", "ready", { timeout: 30_000 });
  const tools = row.getByTestId("mcp-tool");
  await expect(tools).toHaveCount(3);
  const on = (name) => row.getByRole("switch", { name, exact: true });
  await expect(on("get_item")).toHaveAttribute("aria-checked", "true");
  await expect(on("create_item")).toHaveAttribute("aria-checked", "false");
  await expect(on("delete_item")).toHaveAttribute("aria-checked", "false");
  await on("delete_item").click();
  await expect(on("delete_item")).toHaveAttribute("aria-checked", "true");
});

test("a tool that only reads runs without a card (CH-M2)", async ({ appPage, api, e2e }) => {
  const question = "42 [MOCK:tool=items_get_item][MOCK:tokens=2]";
  conversationId = await startConversation(appPage, assistant.id, question);
  await lastAnswer(api, conversationId, question);
  await expect(appPage.getByTestId("approval-card")).toHaveCount(0);
  expect(callsOf(e2e, "get_item")).toEqual([{ tool: "get_item", arguments: { id: "42" } }]);
});

test("a destructive tool asks, in its server's words (CH-M3)", async ({ appPage, api, e2e }) => {
  const question = "7 [MOCK:tool=items_delete_item][MOCK:tokens=2]";
  const card = appPage.getByTestId("approval-card");
  await sendFromComposer(appPage, question);
  await expect(card).toBeVisible({ timeout: 30_000 });
  const lang = await windowLanguage(appPage);
  await expect(appPage.getByTestId("approval-card-explanation")).toHaveText(
    localeText(lang, "permissions:explain.mcp", { server: "Items", tool: "delete_item" })
  );
  await appPage.getByTestId("approval-refuse").click();
  await lastAnswer(api, conversationId, question);
  expect(callsOf(e2e, "delete_item")).toEqual([]);

  const again = "8 [MOCK:tool=items_delete_item][MOCK:tokens=2]";
  await sendFromComposer(appPage, again);
  await expect(card).toBeVisible({ timeout: 30_000 });
  await appPage.getByTestId("approval-allow-once").click();
  await lastAnswer(api, conversationId, again);
  expect(callsOf(e2e, "delete_item")).toEqual([{ tool: "delete_item", arguments: { id: "8" } }]);
});

test("a switch takes the server out of what the model reads (CH-M4)", async ({ appPage, api }) => {
  expect(await givenItems(appPage, api, conversationId)).toEqual(GIVEN);
  await sendFromComposer(appPage, "/mcp");
  const mcp = appPage.getByTestId("mcp-window");
  const here = mcp.getByRole("switch", { name: "Items", exact: true });
  await here.click();
  await expect(here).toHaveAttribute("aria-checked", "false");
  await appPage.keyboard.press("Escape");
  await expect(mcp).toHaveCount(0);
  expect(await givenItems(appPage, api, conversationId)).toEqual(NOT_GIVEN);
  expect(await givenItems(appPage, api)).toEqual(GIVEN);

  const row = serverRow(await openSettings(appPage), "Items");
  await row.getByTestId("mcp-server-toggle").click();
  await row.getByRole("switch").first().click();
  await expect(row).toHaveAttribute("data-state", "off");
  expect(await givenItems(appPage, api)).toEqual(NOT_GIVEN);
});

test("a server that fails is explained, and never holds an answer (CH-M5)", async ({
  appPage,
  api,
  e2e,
}) => {
  await api.post("/mcp/servers", {
    name: "Nowhere",
    kind: "local",
    command: "uvx-erudi-e2e server",
  });
  // The one the conversation counts on: its tools are known, then its program changes.
  const added = await api.post("/mcp/servers", {
    name: "Shaky",
    kind: "local",
    command: quoted([...e2e.mcpServer]),
  });
  const { id } = added.servers.find((server) => server.name === "Shaky");
  const state = (wanted) =>
    pollUntil(
      async () => {
        const { servers } = await api.get("/mcp/servers");
        return servers.find((server) => server.id === id)?.state === wanted ? true : null;
      },
      { timeoutMs: 30_000, what: `the server ${wanted}` }
    );
  await state("ready");
  await api.patch(`/mcp/servers/${id}`, {
    command: quoted([...e2e.mcpServer, "--refuse", "no database here"]),
  });
  await state("failed");

  const card = await openSettings(appPage);
  await expect(serverRow(card, "Nowhere")).toHaveAttribute("data-state", "missing_program");
  await expect(serverRow(card, "Nowhere")).toContainText("uvx-erudi-e2e");
  await serverRow(card, "Shaky").getByTestId("mcp-server-toggle").click();
  await expect(serverRow(card, "Shaky")).toContainText("no database here");

  await startConversation(appPage, assistant.id, "Hello [MOCK:tokens=2]");
  const lang = await windowLanguage(appPage);
  await expect(appPage.getByTestId("mcp-unavailable")).toHaveText(
    localeText(lang, "mcp:trace.unavailable", { server: "Shaky" }),
    { timeout: 30_000 }
  );
});

test("an online server takes the right key alone, shown nowhere (CH-M6)", async ({
  appPage,
  e2e,
}) => {
  const port = await new Promise((resolve) => {
    const probe = net.createServer().listen(0, "127.0.0.1", () => {
      const free = probe.address().port;
      probe.close(() => resolve(free));
    });
  });
  const [program, ...args] = e2e.mcpServer;
  onlineServer = spawn(program, [...args, "--http", String(port), "--key", KEY], {
    stdio: "ignore",
  });
  const card = await openSettings(appPage);
  await card.getByTestId("mcp-add").click();
  await card.getByTestId("mcp-name").fill("Online items");
  await card.getByTestId("mcp-url").fill(`http://127.0.0.1:${port}/mcp`);
  await card.getByTestId("mcp-key").fill("e2e-mcp-wrong-key");
  await card.getByTestId("mcp-save").click();
  const row = serverRow(card, "Online items");
  await expect(row).toHaveAttribute("data-state", "key_refused", { timeout: 30_000 });

  await row.getByTestId("mcp-edit").click();
  await expect(card.getByTestId("mcp-key")).toHaveValue("");
  await card.getByTestId("mcp-key").fill(KEY);
  await card.getByTestId("mcp-save").click();
  await expect(serverRow(card, "Online items")).toHaveAttribute("data-state", "ready", {
    timeout: 30_000,
  });
  for (const log of [e2e.backendLog, e2e.appLog]) {
    const text = fs.readFileSync(log, "utf8");
    expect(text).not.toContain(KEY);
    expect(text).not.toContain("e2e-mcp-wrong-key");
  }
});

test.afterAll(() => {
  onlineServer?.kill();
});
