/**
 * model-update: an installed model updated to its newer release (#560), on the
 * catalog that catalog.spec.js published between the two launches: two releases
 * of one lineup, each downloaded from a fixture repository. The older one is
 * installed from the catalog and answers a conversation; its row then offers
 * the newer one. The mock holds that download halfway: the row counts it, and a
 * reload of the window does not lose it. Once let go, the conversation open on
 * the old model shows the new one by itself, the old model is gone from the
 * list and from the disk, and the next message is answered by the new one.
 */
import fs from "node:fs";
import { RELEASES } from "./helpers/catalog";
import { sendFromComposer, startConversation } from "./helpers/conversation";
import { readE2eEnvironment } from "./helpers/environment";
import { SLOW_HOLD_TOKEN } from "./helpers/hfFixtures";
import { releaseHold, waitForHold } from "./helpers/mockControl";
import { waitForDownload, waitForFinalModel } from "./helpers/provision";
import { onLaunch } from "./helpers/relaunch";
import { expect, test } from "./fixtures";

test.describe.configure({ mode: "serial" });
// Each test's own waits add up to less, so a slow runner fails on the wait that
// was too long.
const TEST_MS = 120_000;

const { older, newer } = RELEASES;
const tokens = (n) => Array.from({ length: n }, (_, i) => `tok${i + 1}`).join(" ");
const launch = readE2eEnvironment(process.env);
let old;
let conversationId;

const rowOf = (page, id) =>
  page.locator(`[data-testid="installed-model-row"][data-model-id="${id}"]`);
const lastAnswer = (page) =>
  page.locator('[data-testid="message"][data-sender="assistant"]').last();

async function open(page, route) {
  await page.evaluate((hash) => {
    window.location.hash = hash;
  }, `#/erudi/${route}`);
}

onLaunch(launch, 2, () => {
  test("the older release is installed from the catalog and answers", async ({ appPage, api }) => {
    test.setTimeout(TEST_MS);
    const row = (await api.get("/llms/remote")).find((model) => model.link === older.link);
    const job = await api.post(`/llms/${row.id}/download`);
    const done = await waitForDownload(api, job.id, { timeoutMs: 20_000 });
    old = await waitForFinalModel(api, done.local_model_id, { timeoutMs: 20_000 });

    conversationId = await startConversation(appPage, old.id, "Before [MOCK:tokens=3]");
    await expect(lastAnswer(appPage)).toHaveAttribute("data-streaming", "false", {
      timeout: 30_000,
    });
    await expect(appPage.getByTestId("conversation-model-picker")).toContainText(older.name);
  });

  test("CH-C3 the update says what it does before it starts, and a reload keeps it", async ({
    appPage,
    controlDir,
  }) => {
    test.setTimeout(TEST_MS);
    await open(appPage, "models");
    const row = rowOf(appPage, old.id);
    await expect(row.getByTestId("installed-model-state")).toHaveAttribute(
      "data-state",
      "available"
    );
    await row.getByTestId("installed-model-update").click();
    const dialog = appPage.getByTestId("update-dialog");
    await expect(dialog).toContainText(older.name);
    // The new model, the conversation that moves, the old model that goes.
    await expect(dialog.getByTestId("update-facts").locator("p")).toHaveCount(3);
    await expect(dialog.getByRole("switch")).toHaveAttribute("aria-checked", "false");
    await dialog.getByTestId("update-confirm").click();
    await expect(dialog).toHaveCount(0);

    await waitForHold(controlDir, SLOW_HOLD_TOKEN, { timeoutMs: 20_000 });
    const updating = row.getByTestId("installed-model-updating");
    await expect(updating).toContainText(/[1-9][0-9]?\s?%/, { timeout: 8_000 });

    await appPage.reload();
    await expect(appPage.getByTestId("loading-screen")).toHaveCount(0, { timeout: 60_000 });
    await expect(updating).toBeVisible();
    await expect(appPage.getByTestId("download-widget")).toBeVisible();
  });

  test("CH-C4 the open conversation moves to the new model and the old one goes", async ({
    appPage,
    api,
    controlDir,
  }) => {
    test.setTimeout(TEST_MS);
    await open(appPage, `conversations/${conversationId}`);
    const picker = appPage.getByTestId("conversation-model-picker");
    await expect(picker).toContainText(older.name);
    releaseHold(controlDir, SLOW_HOLD_TOKEN);
    await expect(picker).toContainText(newer.name, { timeout: 30_000 });

    await expect
      .poll(async () => (await api.get("/llms/local")).map((model) => model.id), {
        timeout: 20_000,
      })
      .not.toContain(old.id);
    expect(fs.existsSync(old.link)).toBe(false);
    const updated = (await api.get("/llms/local")).find((model) => model.name === newer.name);
    expect((await api.get(`/conversations/${conversationId}`)).llm_id).toBe(updated.id);

    await sendFromComposer(appPage, "After [MOCK:tokens=4]");
    await expect(lastAnswer(appPage).getByTestId("message-bubble")).toHaveText(tokens(4), {
      timeout: 45_000,
    });

    await open(appPage, "models");
    await expect(rowOf(appPage, updated.id)).toBeVisible();
    await expect(rowOf(appPage, old.id)).toHaveCount(0);
  });
});
