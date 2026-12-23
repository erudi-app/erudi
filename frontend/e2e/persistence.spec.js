/**
 * persistence: what a quit and a relaunch keep. On the first launch a model
 * is installed through the app's download path and a conversation with it is
 * answered and titled; the runner quits the app (its close is checked) and
 * starts it again on the same data root. On the second launch the model's row
 * and its weights, the conversation and its messages are still there, in the
 * window and in the backend, and one more turn passes on the model with the
 * exchange from before the quit as its history.
 */
import fs from "node:fs";
import path from "node:path";
import {
  carrierText,
  sendFromComposer,
  startConversation,
  turnRequests,
} from "./helpers/conversation";
import { readE2eEnvironment } from "./helpers/environment";
import { HF_FIXTURES } from "./helpers/hfFixtures";
import { readJournal } from "./helpers/mockControl";
import { pollUntil } from "./helpers/poll";
import { provisionModel } from "./helpers/provision";
import { keepForRelaunch, keptFromFirstLaunch, onLaunch } from "./helpers/relaunch";
import { expect, test } from "./fixtures";

test.describe.configure({ mode: "serial" });

const tokens = (n) => Array.from({ length: n }, (_, i) => `tok${i + 1}`).join(" ");
const MOCK_TITLE = "Mock Title";
const BEFORE = "Remember this exchange [MOCK:tokens=6]";
const AFTER = "And after the relaunch? [MOCK:tokens=4]";
const KEPT = "persistence";
const launch = readE2eEnvironment(process.env);

const answers = (page) => page.locator('[data-testid="message"][data-sender="assistant"]');
const bubbleOf = (message) => message.getByTestId("message-bubble");
const CAPABILITIES = ["supports_tools", "supports_tools_wire", "supports_vision"];

/** Every file under `dir`, by its path relative to it, with its size. */
function filesUnder(dir) {
  const out = {};
  for (const entry of fs.readdirSync(dir, { withFileTypes: true, recursive: true })) {
    if (!entry.isFile()) continue;
    const full = path.join(entry.parentPath ?? entry.path, entry.name);
    out[path.relative(dir, full).split(path.sep).join("/")] = fs.statSync(full).size;
  }
  return out;
}

/** The stored rows of `conversationId` once the last one answers `question`. */
async function rowsAnswering(api, conversationId, question) {
  return pollUntil(
    async () => {
      const all = (await api.get(`/conversations/${conversationId}`)).messages;
      const at = all.findIndex((r) => r.sender === "user" && r.content === question);
      return at >= 0 && all[at + 1]?.sender === "llm" && at + 2 === all.length ? all : null;
    },
    { timeoutMs: 20_000, what: `the stored answer to ${JSON.stringify(question)}` }
  );
}

onLaunch(launch, 1, () => {
  test("a model installed and a conversation answered and titled, before the quit", async ({
    appPage,
    api,
    e2e,
  }) => {
    const model = await provisionModel(api);
    const weights = filesUnder(model.link);
    expect(Object.keys(weights)).toEqual(expect.arrayContaining(HF_FIXTURES.reference.weights));

    const conversationId = await startConversation(appPage, model.id, BEFORE);
    const answer = answers(appPage).last();
    await expect(answer).toHaveAttribute("data-streaming", "false", { timeout: 30_000 });
    await expect(bubbleOf(answer)).toHaveText(tokens(6));
    const rows = await rowsAnswering(api, conversationId, BEFORE);
    const row = appPage.locator(
      `[data-testid="conversation-row"][data-conversation-id="${conversationId}"]`
    );
    await expect(row.getByTestId("conversation-row-name")).toHaveText(MOCK_TITLE);

    keepForRelaunch(e2e.dataRoot, KEPT, {
      model: Object.fromEntries(
        ["id", "name", "link", "local", ...CAPABILITIES].map((k) => [k, model[k]])
      ),
      weights,
      conversationId,
      rows: rows.map((r) => ({ id: r.id, sender: r.sender, content: r.content })),
    });
  });
});

onLaunch(launch, 2, () => {
  test("the model's row and its weights are still there after the relaunch", async ({
    api,
    e2e,
  }) => {
    const kept = keptFromFirstLaunch(e2e.dataRoot, KEPT);
    const row = await api.get(`/llms/${kept.model.id}`);
    expect(Object.fromEntries(Object.keys(kept.model).map((k) => [k, row[k]]))).toEqual(kept.model);
    expect((await api.get("/llms/local")).map((m) => m.id)).toContain(kept.model.id);
    // The same files, the same sizes, where the row points.
    expect(filesUnder(row.link)).toEqual(kept.weights);
  });

  test("the conversation and its messages are still there, in the window too", async ({
    appPage,
    api,
    e2e,
  }) => {
    const kept = keptFromFirstLaunch(e2e.dataRoot, KEPT);
    const conversation = await api.get(`/conversations/${kept.conversationId}`);
    expect(conversation.name).toBe(MOCK_TITLE);
    expect(
      conversation.messages.map((r) => ({ id: r.id, sender: r.sender, content: r.content }))
    ).toEqual(kept.rows);

    await appPage.getByTestId("loading-screen").waitFor({ state: "detached", timeout: 60_000 });
    await appPage.evaluate((id) => {
      window.location.hash = `#/erudi/conversations/${id}`;
    }, kept.conversationId);
    // The history list beside it names the conversation by its title.
    const listed = appPage.locator(
      `[data-testid="conversation-row"][data-conversation-id="${kept.conversationId}"]`
    );
    await expect(listed.getByTestId("conversation-row-name")).toHaveText(MOCK_TITLE);
    const messages = appPage.getByTestId("message");
    await expect(messages).toHaveCount(kept.rows.length);
    for (const [i, row] of kept.rows.entries()) {
      await expect(messages.nth(i)).toHaveAttribute("data-row-id", String(row.id));
      await expect(bubbleOf(messages.nth(i))).toHaveText(row.content);
    }
  });

  test("one more turn passes on the model after the relaunch", async ({
    appPage,
    api,
    controlDir,
    e2e,
  }) => {
    const kept = keptFromFirstLaunch(e2e.dataRoot, KEPT);
    await expect(appPage).toHaveURL(new RegExp(`#/erudi/conversations/${kept.conversationId}$`));
    await sendFromComposer(appPage, AFTER);
    const answer = answers(appPage).last();
    await expect(answer).toHaveAttribute("data-streaming", "false", { timeout: 60_000 });
    await expect(answer).toHaveAttribute("data-error", "false");
    await expect(bubbleOf(answer)).toHaveText(tokens(4));

    const rows = await rowsAnswering(api, kept.conversationId, AFTER);
    expect(rows.map((r) => r.content)).toEqual([
      ...kept.rows.map((r) => r.content),
      AFTER,
      tokens(4),
    ]);
    // The model got the exchange from before the quit, then the new message.
    const [request] = turnRequests(readJournal(controlDir)).filter(
      (r) => carrierText(r.body) === AFTER
    );
    const history = request.body.messages.filter((m) => m.role !== "system");
    expect(history.map((m) => [m.role, m.content])).toEqual([
      ["user", BEFORE],
      ["assistant", tokens(6)],
      ["user", AFTER],
    ]);
  });
});
