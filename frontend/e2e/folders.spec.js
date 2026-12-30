/**
 * folders: a conversation that works in a folder of the user's
 * (QA-SCENARIOS.md, "The agent's shell"; CH-S9 to CH-S14). The system's folder
 * dialog cannot be driven, so the folder enters by the route the dialog's
 * answer takes (`POST /conversations/` with `folder_path`); the home page then
 * offers it as a recent folder, which the spec picks like a user. The folders
 * are the spec's own, under the data root; the shell is the real one.
 */
import fs from "node:fs";
import path from "node:path";
import { conversationIdFromUrl, openNewChat, sendFromComposer } from "./helpers/conversation";
import { localeText, windowLanguage } from "./helpers/locales";
import { pollUntil } from "./helpers/poll";
import { provisionKnowledgeBaseAssistant, provisionModel } from "./helpers/provision";
import { expect, test } from "./fixtures";

test.describe.configure({ mode: "serial" });

let assistant = null;
let folder = null;
let conversationId = null;

const say = async (page, key, values) => localeText(await windowLanguage(page), key, values);
const toolRows = async (api, id) => {
  const { messages } = await api.get(`/conversations/${id}`);
  return messages.flatMap((m) => (m.trace || []).filter((e) => e.t === "tool_result"));
};
test("an assistant and a folder a conversation already works in", async ({ api, e2e }) => {
  const model = await provisionModel(api);
  const source = path.join(e2e.dataRoot, "e2e-folders-kb");
  fs.mkdirSync(source, { recursive: true });
  const notes = path.join(source, "notes.txt");
  fs.writeFileSync(notes, "The agent works in the user's folder.\n");
  assistant = await provisionKnowledgeBaseAssistant(api, model, {
    name: "Folder Notes",
    paths: [notes],
  });
  folder = path.join(e2e.dataRoot, "Rapport-Q4");
  fs.mkdirSync(folder);
  // Its one path, as the backend resolves it (a temporary folder can be a link).
  folder = fs.realpathSync.native(folder);
  fs.writeFileSync(path.join(folder, "report.txt"), "the user's report\n");
  const first = await api.post("/conversations/", { llm_id: assistant.id, folder_path: folder });
  expect(first.folder.name).toBe("Rapport-Q4");
  // Erudi's own data is refused, whoever asks.
  const refused = await api
    .post("/conversations/folders/check", { path: path.join(e2e.dataRoot, "data") })
    .then(() => null)
    .catch((error) => String(error));
  expect(refused).toContain("422");
});

test("a conversation started in a recent folder reads it, and changes it (CH-S9)", async ({
  appPage,
  api,
}) => {
  await openNewChat(appPage, assistant.id);
  await expect(appPage.getByTestId("folder-picker")).toHaveText(
    await say(appPage, "chat:folder.free")
  );
  await appPage.getByTestId("folder-picker").click();
  await appPage.getByTestId("folder-recent").filter({ hasText: "Rapport-Q4" }).click();
  await expect(appPage.getByTestId("folder-picker")).toHaveText("Rapport-Q4");
  await sendFromComposer(appPage, "cat report.txt [MOCK:tool=bash][MOCK:tokens=2]");
  await expect(appPage.getByTestId("conversation-folder")).toContainText("Rapport-Q4");
  conversationId = await pollUntil(() => conversationIdFromUrl(appPage.url()), {
    what: "the new conversation's page",
  });
  await pollUntil(
    async () =>
      (await toolRows(api, conversationId)).some((r) => r.text.includes("the user's report")) ||
      null,
    { timeoutMs: 30_000, what: "the file read by the agent" }
  );
  await expect(
    appPage
      .locator(`[data-conversation-id="${conversationId}"]`)
      .getByTestId("conversation-row-folder")
  ).toContainText("Rapport-Q4");

  await sendFromComposer(
    appPage,
    "mkdir sorted && mv report.txt sorted/ [MOCK:tool=bash][MOCK:tokens=2]"
  );
  // A file of the user's: its move waits on a card (CH-S14).
  await expect(appPage.getByTestId("approval-card")).toBeVisible({ timeout: 30_000 });
  await expect(appPage.getByTestId("approval-card-explanation")).toHaveText(
    await say(appPage, "permissions:explain.shell.moved_one", {
      name: "report.txt",
      to: "sorted/report.txt",
    })
  );
  expect(fs.readdirSync(folder)).toEqual(["report.txt"]);
  await appPage.getByTestId("approval-allow-once").click();
  await pollUntil(async () => fs.existsSync(path.join(folder, "sorted", "report.txt")) || null, {
    timeoutMs: 30_000,
    what: "the file moved in the user's folder",
  });
  // Nothing of Erudi's stays there.
  expect(fs.readdirSync(folder)).toEqual(["sorted"]);
});

test("a delete in it waits on a card, the file still there (CH-S10)", async ({ appPage }) => {
  await sendFromComposer(appPage, "rm -r sorted [MOCK:tool=bash][MOCK:tokens=2]");
  await expect(appPage.getByTestId("approval-card")).toBeVisible({ timeout: 30_000 });
  await expect(appPage.getByTestId("approval-card-explanation")).toContainText("sorted");
  expect(fs.existsSync(path.join(folder, "sorted", "report.txt"))).toBe(true);
  await appPage.getByTestId("approval-refuse").click();
  await expect(appPage.getByTestId("approval-card")).toHaveCount(0);
  expect(fs.existsSync(path.join(folder, "sorted", "report.txt"))).toBe(true);
});

test("a folder moved away is said missing, and comes back by itself (CH-S11)", async ({
  appPage,
}) => {
  const away = `${folder}-away`;
  fs.renameSync(folder, away);
  await appPage.evaluate(() => window.dispatchEvent(new Event("focus")));
  await expect(appPage.getByTestId("folder-missing")).toContainText(
    await say(appPage, "chat:folder.missingNotice", { path: folder })
  );
  await expect(appPage.getByTestId("conversation-folder")).toHaveAttribute("data-missing", "true");
  expect(fs.existsSync(folder)).toBe(false);
  fs.renameSync(away, folder);
  await expect(appPage.getByTestId("folder-missing")).toHaveCount(0, { timeout: 15_000 });
});

test("deleting the conversation leaves the folder (CH-S12)", async ({ appPage, api }) => {
  const row = appPage.locator(
    `[data-testid="conversation-row"][data-conversation-id="${conversationId}"]`
  );
  await row.hover();
  await row
    .getByRole("button", { name: await say(appPage, "chat:history.deleteConversation") })
    .click();
  await expect(appPage.getByTestId("delete-keeps-folder")).toContainText("Rapport-Q4");
  await appPage
    .getByRole("dialog")
    .getByRole("button", { name: await say(appPage, "common:actions.delete") })
    .click();
  await pollUntil(
    async () => !(await api.get("/conversations/")).some((c) => c.id === conversationId) || null,
    { what: "the conversation deleted" }
  );
  expect(fs.readFileSync(path.join(folder, "sorted", "report.txt"), "utf8")).toBe(
    "the user's report\n"
  );
});
