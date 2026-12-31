/**
 * memory: what the agent remembers (QA-SCENARIOS.md, "The agent's memory"; the
 * CH-K scenarios of the `agent_memory` capability in
 * backend/tests/quality/coverage.json). The mock calls `bash` with the user's
 * own words as the command (`[MOCK:tool=bash]`), the real bashkit runs
 * `remember` and `note`, and `[MOCK:echo-history]` answers with the request
 * itself, so a test reads what the model was given:
 *
 * - `remember` waits on a card that says what will be remembered; refused, no
 *   file is written; allowed once, the file is in the instance's home
 *   (`<data root>/data/home/memory`, never ~/.erudi) (CH-K1);
 * - the next conversation's request carries the title and not the detail; an
 *   ephemeral conversation's carries neither (CH-K2);
 * - `note` runs without a card, and `/memory` shows it under this conversation
 *   only (CH-K3);
 * - in the Settings, an edit is written to the file, and one made elsewhere
 *   while the editor is open is never written over (CH-K4);
 * - the general switch off takes the titles out of the request (CH-K5);
 * - "Forget everything" asks first, and says the Trash (CH-K6). It is
 *   cancelled: the runner's own Trash gets nothing.
 *
 * As in shell.spec.js, the turns run on a Knowledge Base assistant: a tool step
 * needs a turn that carries tools on the fixture model's verified wire.
 */
import fs from "node:fs";
import path from "node:path";
import { openNewChat, sendFromComposer, startConversation } from "./helpers/conversation";
import { localeText, windowLanguage } from "./helpers/locales";
import { pollUntil } from "./helpers/poll";
import { provisionKnowledgeBaseAssistant, provisionModel } from "./helpers/provision";
import { expect, test } from "./fixtures";

test.describe.configure({ mode: "serial" });

const TITLE = "Reports are quarterly";
const DETAIL = "One PDF per quarter, T1 to T4";
const NOTE = "Amounts in euros";
const REMEMBER = `remember "${TITLE}" "${DETAIL}" [MOCK:tool=bash][MOCK:tokens=2]`;
const WAITING_FOR_APPROVAL = "[Waiting for the user's approval.]";

let assistant = null;
let conversationId = null;

const memoryFolder = (e2e) => path.join(e2e.dataRoot, "data", "home", "memory");
const memoryFiles = (e2e) =>
  fs.existsSync(memoryFolder(e2e))
    ? fs.readdirSync(memoryFolder(e2e)).filter((name) => name.endsWith(".md"))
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

/** What a new conversation's model is given, as the mock echoes it. */
async function requestOfANewConversation(page, api) {
  const question = "What do you know? [MOCK:echo-history]";
  const id = await startConversation(page, assistant.id, question);
  return lastAnswer(api, id, question);
}

async function openSettings(page) {
  await page.evaluate(() => {
    window.location.hash = "#/erudi/settings";
  });
  const memory = page.getByTestId("settings-memory");
  await expect(memory).toBeVisible();
  return memory;
}

test("an assistant whose conversations have a memory", async ({ api, e2e }) => {
  const model = await provisionModel(api);
  const source = path.join(e2e.dataRoot, "e2e-memory");
  fs.mkdirSync(source, { recursive: true });
  const document = path.join(source, "memory-notes.txt");
  fs.writeFileSync(document, "The memory is made of files.\n");
  assistant = await provisionKnowledgeBaseAssistant(api, model, {
    name: "Memory Notes",
    paths: [document],
  });
});

test("remembering waits on a card; refused nothing is kept, allowed it is a file (CH-K1)", async ({
  appPage,
  api,
  e2e,
}) => {
  const card = appPage.getByTestId("approval-card");
  conversationId = await startConversation(appPage, assistant.id, REMEMBER);
  await expect(card).toBeVisible({ timeout: 30_000 });
  const lang = await windowLanguage(appPage);
  await expect(appPage.getByTestId("approval-card-explanation")).toHaveText(
    localeText(lang, "permissions:explain.shell.remembers", { title: TITLE })
  );
  await expect(card).toContainText(localeText(lang, "permissions:tools.memory.global.label"));
  // The very text that would be kept, under its title.
  await expect(appPage.getByTestId("approval-card-memory")).toContainText(TITLE);
  await expect(appPage.getByTestId("approval-card-memory-detail")).toHaveText(DETAIL);
  await appPage.getByTestId("approval-refuse").click();
  await lastAnswer(api, conversationId, REMEMBER);
  expect(memoryFiles(e2e)).toEqual([]);

  await sendFromComposer(appPage, REMEMBER);
  await expect(card).toBeVisible({ timeout: 30_000 });
  expect(memoryFiles(e2e)).toEqual([]);
  await appPage.getByTestId("approval-allow-once").click();
  const [file, ...others] = await pollUntil(
    async () => (memoryFiles(e2e).length > 0 ? memoryFiles(e2e) : null),
    { timeoutMs: 30_000, what: "the memory's file" }
  );
  expect(others).toEqual([]);
  expect(fs.readFileSync(path.join(memoryFolder(e2e), file), "utf8")).toBe(`${TITLE}\n${DETAIL}\n`);
  await lastAnswer(api, conversationId, REMEMBER);
});

test("every later conversation reads the title, an ephemeral one nothing (CH-K2)", async ({
  appPage,
  api,
}) => {
  const given = await requestOfANewConversation(appPage, api);
  expect(given).toContain(TITLE);
  expect(given).not.toContain(DETAIL);

  await openNewChat(appPage, assistant.id);
  await appPage.getByTestId("home-ephemeral-toggle").click();
  await sendFromComposer(appPage, "What do you know now? [MOCK:echo-history]");
  const answer = appPage.locator('[data-testid="message"][data-sender="assistant"]').last();
  await expect(answer).toHaveAttribute("data-streaming", "false", { timeout: 30_000 });
  await expect(answer).toContainText("[echo-history]");
  await expect(answer).not.toContainText(TITLE);
});

test("a note runs without a card and belongs to its conversation (CH-K3)", async ({
  appPage,
  api,
}) => {
  const question = `note "${NOTE}" "without tax" [MOCK:tool=bash][MOCK:tokens=2]`;
  conversationId = await startConversation(appPage, assistant.id, question);
  await lastAnswer(api, conversationId, question);
  await expect(appPage.getByTestId("approval-card")).toHaveCount(0);

  await sendFromComposer(appPage, "/memory");
  const memory = appPage.getByTestId("memory-window");
  await expect(memory.getByTestId("memory-row")).toHaveCount(1);
  await expect(memory.getByTestId("memory-row")).toContainText(NOTE);
  await memory.getByTestId("memory-tab-global").click();
  await expect(memory.getByTestId("memory-row")).toContainText(TITLE);
  await appPage.keyboard.press("Escape");
  await expect(memory).toHaveCount(0);

  expect(await requestOfANewConversation(appPage, api)).not.toContain(NOTE);
});

test("the Settings correct a memory, never over a change made elsewhere (CH-K4)", async ({
  appPage,
  e2e,
}) => {
  const memory = await openSettings(appPage);
  const file = path.join(memoryFolder(e2e), memoryFiles(e2e)[0]);
  await memory.getByTestId("memory-row").click();
  await expect(memory.getByTestId("memory-detail")).toHaveValue(DETAIL);
  await memory.getByTestId("memory-detail").fill("Two PDFs per quarter");
  await memory.getByTestId("memory-save").click();
  await expect(memory.getByTestId("memory-editor")).toHaveCount(0);
  expect(fs.readFileSync(file, "utf8")).toBe(`${TITLE}\nTwo PDFs per quarter\n`);

  await memory.getByTestId("memory-row").click();
  await memory.getByTestId("memory-detail").fill("typed in the app");
  fs.writeFileSync(file, `${TITLE}\r\nsaved by another editor\r\n`);
  await memory.getByTestId("memory-save").click();
  await expect(memory.getByTestId("memory-changed")).toContainText("saved by another editor");
  await expect(memory.getByTestId("memory-detail")).toHaveValue("typed in the app");
  expect(fs.readFileSync(file, "utf8")).toContain("saved by another editor");
  await memory.getByTestId("memory-take-theirs").click();
  await expect(memory.getByTestId("memory-detail")).toHaveValue("saved by another editor");
  await memory.getByTestId("memory-cancel").click();
});

test("switched off, no conversation reads the memory (CH-K5)", async ({ appPage, api }) => {
  const memory = await openSettings(appPage);
  const saved = (value) =>
    pollUntil(
      async () => ((await api.get("/user_settings/")).agent_memory_enabled === value ? true : null),
      { timeoutMs: 10_000, what: `the memory's switch saved as ${value}` }
    );
  // The first switch is the memory's, the second the cloud models'.
  await memory.getByRole("switch").first().click();
  await saved(false);
  expect(await requestOfANewConversation(appPage, api)).not.toContain(TITLE);
  // The memories themselves stay.
  await (await openSettings(appPage)).getByRole("switch").first().click();
  await saved(true);
  expect(await requestOfANewConversation(appPage, api)).toContain(TITLE);
});

test("forgetting everything asks first, and says where it goes (CH-K6)", async ({
  appPage,
  e2e,
}) => {
  const memory = await openSettings(appPage);
  await memory.getByTestId("memory-forget-all").click();
  const lang = await windowLanguage(appPage);
  await expect(
    appPage.getByText(localeText(lang, "memory:card.forgetAllBody_one"), { exact: true })
  ).toBeVisible();
  await appPage.getByTestId("memory-forget-all-dialog-cancel").click();
  expect(memoryFiles(e2e)).toHaveLength(1);
});
