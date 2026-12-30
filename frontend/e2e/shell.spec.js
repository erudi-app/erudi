/**
 * shell: the agent's shell in a conversation (QA-SCENARIOS.md, "The agent's
 * shell"; the CH-S scenarios of the `shell` capability in
 * backend/tests/quality/coverage.json). The mock calls `bash` with the user's
 * own words as the command (`[MOCK:tool=bash]`: a string argument gets the
 * message's words without its directives), and the real bashkit runs it on a
 * mirror of the conversation's work folder, in the instance's home
 * (`<data root>/data/home`, never the installed app's ~/.erudi):
 *
 * - a command that creates runs without a card, the work folder appears, and
 *   the trace shows the command and "Open the folder" (CH-S1);
 * - a delete stops on a card that names the command and says what goes to
 *   the Trash; refused, the file stays (CH-S2);
 * - with creation set to Ask in the conversation, a card for a new file,
 *   allowed once, writes it: what an approval applies (CH-S3; nothing goes to
 *   the runner's Trash);
 * - Stop while a command deletes then sleeps ends the turn at once, and the
 *   file is still there: a stopped command's effects are never applied (CH-S4).
 *
 * A tool step needs a turn that carries tools on the fixture model's verified
 * wire, so the turns run on a Knowledge Base assistant, as in approvals.spec.js.
 */
import fs from "node:fs";
import path from "node:path";
import { sendFromComposer, startConversation } from "./helpers/conversation";
import { pollUntil } from "./helpers/poll";
import { provisionKnowledgeBaseAssistant, provisionModel } from "./helpers/provision";
import { expect, test } from "./fixtures";

test.describe.configure({ mode: "serial" });

const card = (page) => page.getByTestId("approval-card");
const conversationOf = (api, id) => api.get(`/conversations/${id}`);

const WAITING_FOR_APPROVAL = "[Waiting for the user's approval.]";

/** The stored rows of `id` once the last one answers `question` and no card waits. */
async function answered(api, id, question) {
  return pollUntil(
    async () => {
      const conversation = await conversationOf(api, id);
      const all = conversation.messages;
      const at = all.findIndex((r) => r.sender === "user" && r.content === question);
      const last = all.at(-1);
      // A resumed answer is written when its turn ends, after its card's rows
      // flipped: until then the row still holds the pending line.
      const settled =
        last?.sender === "llm" && !String(last.content ?? "").includes(WAITING_FOR_APPROVAL);
      return at >= 0 && settled && !conversation.pending_approval ? all : null;
    },
    { timeoutMs: 30_000, what: `the stored answer to ${JSON.stringify(question)}` }
  );
}

let assistant = null;
let conversationId = null;
let folder = null;

test("an assistant whose conversations carry the shell", async ({ api, e2e }) => {
  const model = await provisionModel(api);
  const source = path.join(e2e.dataRoot, "e2e-shell");
  fs.mkdirSync(source, { recursive: true });
  const notes = path.join(source, "shell-notes.txt");
  fs.writeFileSync(notes, "The shell works in the conversation's folder.\n");
  assistant = await provisionKnowledgeBaseAssistant(api, model, {
    name: "Shell Notes",
    paths: [notes],
  });
});

test("a command that creates runs without a card, in a folder made then (CH-S1)", async ({
  appPage,
  api,
  e2e,
}) => {
  const question = "mkdir out && echo first > out/a.txt [MOCK:tool=bash][MOCK:tokens=2]";
  conversationId = await startConversation(appPage, assistant.id, question);
  await answered(api, conversationId, question);

  const workdir = await api.get(`/conversations/${conversationId}/workdir`);
  expect(workdir.exists).toBe(true);
  // The instance's own home, inside its data root.
  expect(path.resolve(workdir.path).startsWith(path.resolve(e2e.dataRoot))).toBe(true);
  folder = workdir.path;
  expect(fs.readFileSync(path.join(folder, "out", "a.txt"), "utf8")).toBe("first\n");
  await expect(card(appPage)).toHaveCount(0);

  await appPage.getByTestId("trace-strip").last().getByRole("button").first().click();
  const row = appPage.locator('[data-testid="trace-row"][data-kind="command"]').last();
  await expect(row).toHaveText("mkdir out && echo first > out/a.txt");
  await expect(appPage.getByTestId("trace-open-folder").last()).toBeVisible();
});

test("a delete waits on a card saying it goes to the Trash; refused, the file stays (CH-S2)", async ({
  appPage,
  api,
}) => {
  const question = "rm out/a.txt [MOCK:tool=bash][MOCK:tokens=2]";
  await sendFromComposer(appPage, question);

  await expect(card(appPage)).toBeVisible({ timeout: 30_000 });
  await expect(appPage.getByTestId("approval-card-call")).toHaveText("rm out/a.txt");
  await expect(appPage.getByTestId("approval-card-explanation")).toHaveText(
    "Deletes out/a.txt, which will go to the Trash."
  );
  const pending = (await conversationOf(api, conversationId)).pending_approval;
  expect(pending.calls.map((c) => [c.tool, c.tool_key, c.kind])).toEqual([
    ["bash", "files.delete", "command"],
  ]);
  // Nothing is applied while the card waits.
  expect(fs.existsSync(path.join(folder, "out", "a.txt"))).toBe(true);

  await appPage.getByTestId("approval-refuse").click();

  await answered(api, conversationId, question);
  expect(fs.readFileSync(path.join(folder, "out", "a.txt"), "utf8")).toBe("first\n");
});

test("what a card allows is applied: a new file once creation asks (CH-S3)", async ({
  appPage,
  api,
}) => {
  await api.put(`/conversations/${conversationId}/permissions`, {
    rules: [{ tool_key: "files.create", decision: "ask" }],
  });
  const question = "echo second > out/b.txt [MOCK:tool=bash][MOCK:tokens=2]";
  await sendFromComposer(appPage, question);

  await expect(card(appPage)).toBeVisible({ timeout: 30_000 });
  await expect(appPage.getByTestId("approval-card-explanation")).toHaveText(
    "Creates out/b.txt in this conversation's folder."
  );
  expect(fs.existsSync(path.join(folder, "out", "b.txt"))).toBe(false);

  await appPage.getByTestId("approval-allow-once").click();

  await answered(api, conversationId, question);
  expect(fs.readFileSync(path.join(folder, "out", "b.txt"), "utf8")).toBe("second\n");
  await api.put(`/conversations/${conversationId}/permissions`, {
    rules: [{ tool_key: "files.create", decision: null }],
  });
});

test("Stop during a command ends the turn at once and applies nothing (CH-S4)", async ({
  appPage,
  api,
}) => {
  // Never ask: the delete would run without a card, were it applied at all.
  await api.put(`/conversations/${conversationId}/permissions`, { mode: "never_ask" });
  const question = "rm out/a.txt; sleep 20 [MOCK:tool=bash][MOCK:tokens=2]";
  await sendFromComposer(appPage, question);
  // The command is running (its tool step is out) when Stop comes.
  await expect(appPage.getByTestId("composer-stop")).toBeVisible({ timeout: 15_000 });
  await appPage.waitForTimeout(2_000);
  const stopped = Date.now();

  await appPage.getByTestId("composer-stop").click();

  await answered(api, conversationId, question);
  expect(Date.now() - stopped).toBeLessThan(10_000);
  expect(fs.readFileSync(path.join(folder, "out", "a.txt"), "utf8")).toBe("first\n");
  await api.put(`/conversations/${conversationId}/permissions`, { mode: null });
});
