/**
 * download: models come from the Hugging Face mock (tools/inference-mock/
 * hf_mock_server.py) through the app's real download path, exactly as a user
 * gets them. The Models page's search finds the fixture repositories; a download
 * started from a search card shows its progress while the mock holds the
 * transfer mid-file, can be cancelled there without leaving a row or a byte
 * behind, or runs to an installed model whose capabilities are the fixture's
 * and whose search card then reads Installed, its download disabled; a
 * transfer the Hub rate-limits recovers; the provisioning helper installs the
 * reference model; the knowledge base's embedding model is available.
 * Every Hub request went to the mock. The steps build on one another.
 */
import fs from "node:fs";
import path from "node:path";
import { BackendLog, hubUrls } from "./helpers/backendLog";
import {
  HF_FIXTURES,
  OTHER_ENGINE_FIXTURES,
  SLOW_HOLD_TOKEN,
  hfRequests,
} from "./helpers/hfFixtures";
import { localeText, windowLanguage } from "./helpers/locales";
import { readJournal, releaseHold, waitForHold } from "./helpers/mockControl";
import { pollUntil } from "./helpers/poll";
import { provisionModel, waitForFinalModel } from "./helpers/provision";
import { expect, test } from "./fixtures";

test.describe.configure({ mode: "serial" });

const slow = HF_FIXTURES.slow;
// The backend's models folder under the data root (runtime_paths.py).
const modelsDir = (e2e) => path.join(e2e.dataRoot, "data", "models");

/** The download job the window just started for `link`, once it runs. */
async function activeJob(api, link) {
  return pollUntil(
    async () => {
      const job = await api.get("/llms/downloads/status");
      return job.remote_model_id === link && job.status === "running" ? job : null;
    },
    { timeoutMs: 30_000, what: `a running download of ${link}` }
  );
}

/**
 * The search card of `link`, on the page of the results that shows it: they
 * come four a page. A link no page shows answers a locator that matches nothing.
 */
async function searchCard(appPage, link) {
  const search = appPage.getByTestId("hf-search");
  const card = search.getByTestId("hf-search-results").locator(`[data-link="${link}"]`);
  // A single page has no pager; an end's arrow is aria-disabled.
  const turns = async (arrow) =>
    (await arrow.count()) > 0 && (await arrow.getAttribute("aria-disabled")) === "false";
  const previous = search.getByTestId("pager-previous");
  const next = search.getByTestId("pager-next");
  while (await turns(previous)) await previous.click();
  while ((await card.count()) === 0 && (await turns(next))) await next.click();
  return card;
}

/** Start the download of `link` from its search card. */
async function downloadFromSearch(appPage, link) {
  const card = await searchCard(appPage, link);
  await card.getByTestId("catalog-model-download").click();
  await appPage.getByTestId("confirmation-confirm").click();
}

/**
 * The mock holds the second range of the slow weights: by then the first
 * blocks are counted, so the job and the widget show a download under way.
 * The mock trickles the held range, so huggingface_hub's 10 s read timeout
 * never fires however long these checks take.
 */
async function expectProgressWhileHeld(appPage, api, controlDir) {
  await waitForHold(controlDir, SLOW_HOLD_TOKEN);
  const job = await pollUntil(
    async () => {
      const current = await api.get("/llms/downloads/status");
      return current.progress > 0 ? current : null;
    },
    { timeoutMs: 8_000, what: "the held download's progress" }
  );
  expect(job.progress).toBeLessThan(100);
  expect(job.total_bytes).toBeGreaterThanOrEqual(slow.size);
  const widget = appPage.getByTestId("download-widget");
  await expect(widget).toHaveAttribute("data-phase", "downloading");
  await expect(widget).toHaveAttribute("data-progress", /^([1-9]|[1-9][0-9])$/, {
    timeout: 8_000,
  });
  return job;
}

test("the Hugging Face search lists the fixture repositories of the mock", async ({
  appPage,
  controlDir,
}) => {
  await expect(appPage.getByTestId("loading-screen")).toHaveCount(0, { timeout: 60_000 });
  // A first launch: the welcome dialog opens over the home page and closes
  // once the hardware is read; the sidebar leads to the Models page.
  const welcome = appPage.getByTestId("welcome-modal");
  await expect(welcome).toHaveAttribute("data-loading", "false", { timeout: 30_000 });
  await appPage.keyboard.press("Escape");
  await expect(welcome).toHaveCount(0);
  await appPage.getByTestId("sidebar-models").click();
  await expect(appPage.getByTestId("models-page")).toBeVisible();

  const search = appPage.getByTestId("hf-search");
  await search.getByTestId("hf-search-input").fill("erudi fixture");
  await search.getByTestId("hf-search-submit").click();
  await expect(search.getByTestId("hf-search-results")).toBeVisible({ timeout: 30_000 });
  for (const fixture of [HF_FIXTURES.reference, HF_FIXTURES.vision, slow]) {
    await expect(await searchCard(appPage, fixture.link)).toBeVisible();
  }
  // Each engine searches its own format only.
  await expect(await searchCard(appPage, OTHER_ENGINE_FIXTURES.reference.link)).toHaveCount(0);
  const searches = hfRequests(readJournal(controlDir), "/api/models").filter(
    (r) => r.path === "/api/models" && r.status === 200
  );
  const format = new RegExp(`(^|&)filter=${HF_FIXTURES.reference.format}(&|$)`);
  expect(searches.some((r) => format.test(r.query))).toBe(true);
});

test("a download cancelled mid-transfer leaves no row and no partial weights", async ({
  appPage,
  api,
  controlDir,
  e2e,
}) => {
  await downloadFromSearch(appPage, slow.link);
  const job = await activeJob(api, slow.link);
  await expectProgressWhileHeld(appPage, api, controlDir);

  await appPage.getByTestId("download-widget-cancel").click();
  // The transfer sees the cancel at its next block: let it read one.
  releaseHold(controlDir, SLOW_HOLD_TOKEN);
  await expect(appPage.getByTestId("download-widget")).toHaveAttribute("data-phase", "cancelled");

  expect((await api.get(`/llms/downloads/${job.id}/status`)).status).toBe("cancelled");
  const rows = await api.get("/llms/");
  expect(rows.find((row) => row.id === job.local_model_id)).toBeUndefined();
  for (const name of [`temp_${job.local_model_id}`, String(job.local_model_id)]) {
    await pollUntil(() => (fs.existsSync(path.join(modelsDir(e2e), name)) ? null : true), {
      timeoutMs: 20_000,
      what: `${name} removed from the models folder`,
    });
  }
});

test("a download from the search installs the model with the fixture's capabilities", async ({
  appPage,
  api,
  controlDir,
  e2e,
}) => {
  await downloadFromSearch(appPage, slow.link);
  const job = await activeJob(api, slow.link);
  await expectProgressWhileHeld(appPage, api, controlDir);
  releaseHold(controlDir, SLOW_HOLD_TOKEN);
  await expect(appPage.getByTestId("download-widget")).toHaveAttribute("data-phase", "completed", {
    timeout: 60_000,
  });

  const row = await waitForFinalModel(api, job.local_model_id);
  const folder = path.join(modelsDir(e2e), String(row.id));
  expect(path.resolve(row.link)).toBe(path.resolve(folder));
  expect(row).toMatchObject(slow.capabilities);
  expect(fs.statSync(path.join(folder, slow.weights[0])).size).toBe(slow.size);
  expect(fs.existsSync(path.join(modelsDir(e2e), `temp_${row.id}`))).toBe(false);
  expect((await api.get("/llms/local")).map((m) => m.id)).toContain(row.id);
  // The Models page lists it among the installed models.
  await expect(appPage.getByTestId("installed-models-list")).toBeVisible();
  await expect(appPage.getByTestId("installed-models-list")).toContainText(row.name);
  // Its search card no longer offers a second download: it reads Installed,
  // disabled, once the installed list the page reloads names its repository.
  const download = (await searchCard(appPage, slow.link)).getByTestId("catalog-model-download");
  const installed = localeText(await windowLanguage(appPage), "models:explore.installed");
  await expect(download).toHaveText(installed, { timeout: 15_000 });
  await expect(download).toBeDisabled();
});

test("a transfer the Hub rate-limits waits and completes", async ({ api, controlDir }) => {
  const row = await provisionModel(api, { fixture: HF_FIXTURES.rateLimited });
  expect(row.local).toBe(1);
  const weights = hfRequests(
    readJournal(controlDir),
    `/${HF_FIXTURES.rateLimited.link}/resolve/`
  ).filter((r) => r.method === "GET" && r.path.endsWith(`/${HF_FIXTURES.rateLimited.weights[0]}`));
  expect(weights[0].status).toBe(429);
  expect(weights.slice(1).map((r) => r.status)).toContain(302);
});

test("the provisioning helper installs the reference and the vision models", async ({ api }) => {
  // provisionModel checks the three capabilities against the fixture's.
  const reference = await provisionModel(api);
  const vision = await provisionModel(api, { fixture: HF_FIXTURES.vision });
  expect(reference.supports_vision).toBe(false);
  expect(vision.supports_vision).toBe(true);
});

test("the knowledge base's embedding model is available", async ({ appPage, api, controlDir }) => {
  const status = "/knowledge_base/embedding-model/status";
  await appPage.evaluate(() => {
    window.location.hash = "#/erudi/attach_knowledge_base";
  });
  const gate = appPage.getByTestId("embedding-gate");
  if (process.platform !== "darwin") {
    // Windows and Linux: the e5 GGUF ships with the app, nothing to download.
    expect(await api.get(status)).toMatchObject({ available: true, downloading: false });
    await expect(gate).toHaveCount(0);
  } else {
    // macOS (run by the release's macOS job only): the gate downloads the e5
    // snapshot from the mock, through its dialog.
    expect(await api.get(status)).toMatchObject({ available: false });
    await expect(gate).toHaveAttribute("data-state", "prompt");
    await gate.getByTestId("embedding-gate-download").click();
    await expect(gate).toHaveAttribute("data-state", "done", { timeout: 60_000 });
    await gate.getByTestId("embedding-gate-close").click();
    await expect(gate).toHaveCount(0);
    expect(await api.get(status)).toMatchObject({ available: true });
    // snapshot_download asks /resolve for each file (a HEAD), then reads it
    // where the answer points.
    const fetched = hfRequests(
      readJournal(controlDir),
      "/intfloat/multilingual-e5-small/resolve/"
    ).map((r) => r.path.split("/resolve/")[1].split("/").slice(1).join("/"));
    expect(new Set(fetched)).toEqual(
      new Set([
        "config.json",
        "model.safetensors",
        "1_Pooling/config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "sentencepiece.bpe.model",
      ])
    );
  }
  await appPage.evaluate(() => {
    window.location.hash = "#/erudi/models";
  });
});

test("every Hub request went to the Hugging Face mock", ({ controlDir, e2e }) => {
  const journal = readJournal(controlDir);
  expect(hfRequests(journal).length).toBeGreaterThan(0);
  const strays = journal.filter(
    (r) => r.mock === "hf" && ["unknown_route", "handler_error"].includes(r.event)
  );
  expect(strays).toEqual([]);
  expect(hubUrls(new BackendLog(e2e.backendLog).textSince(0))).toEqual([]);
});
