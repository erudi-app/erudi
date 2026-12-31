/**
 * boot: the packaged app starts on a fresh data root, reaches `ready`, opens
 * on the home page (no model yet: the welcome dialog over it) and shows the
 * Models page from what it ships, before any Hugging Face request
 * (the launcher's --e2e points them all at the Hugging Face mock). Its steps follow one another on
 * the same window, so they run in order and stop at the first failure.
 */
import fs from "node:fs";
import { BackendLog } from "./helpers/backendLog";
import { E2E_ENGINE } from "./helpers/hfFixtures";
import { expect, test } from "./fixtures";

test.describe.configure({ mode: "serial" });

test("the window leaves the loading screen for the home page", async ({ appPage }) => {
  // The loading screen holds until the backend is ready (App.jsx).
  await expect(appPage.getByTestId("loading-screen")).toHaveCount(0, { timeout: 60_000 });
  await expect(appPage).toHaveURL(/#\/erudi\/chat$/);
  await expect(appPage.getByTestId("home-page")).toBeVisible();
  await expect(appPage.getByTestId("sidebar")).toBeVisible();
});

test("the window talks to the backend the launcher found ready", async ({ appPage, api, e2e }) => {
  expect(await api.get("/health/")).toMatchObject({ status: "ok", db: "ok" });
  const info = await appPage.evaluate(() => window.backendAPI.getInfo());
  expect(info.ready).toBe(true);
  expect(`http://127.0.0.1:${info.port}`).toBe(e2e.backendUrl);
  // The pill's state is a reading only once one of its own health polls has
  // answered (data-checked); the window then reaches the backend from the
  // renderer, the path every request of the app takes.
  const pill = appPage.getByTestId("connection-status");
  await expect(pill).toHaveAttribute("data-checked", "true");
  await expect(pill).toHaveAttribute("data-state", "connected");
});

test("a first launch greets with the welcome dialog over the home page, which closes", async ({
  appPage,
}) => {
  // No model yet: the composer is disabled and one line leads to Models.
  await expect(appPage.getByTestId("home-no-model")).toBeVisible();
  await expect(appPage.getByTestId("composer-input")).toBeDisabled();
  // Closing it while the hardware is still read opens another popup instead.
  const welcome = appPage.getByTestId("welcome-modal");
  await expect(welcome).toHaveAttribute("data-loading", "false", { timeout: 30_000 });
  await appPage.keyboard.press("Escape");
  await expect(welcome).toHaveCount(0);
});

test("the Models page shows no model installed and the shipped catalog", async ({
  appPage,
  api,
}) => {
  expect(await api.get("/llms/local")).toEqual([]);
  expect((await api.get("/llms/remote")).length).toBeGreaterThan(0);
  await appPage.getByTestId("home-choose-model").click();
  await expect(appPage).toHaveURL(/#\/erudi\/models$/);
  await expect(appPage.getByTestId("models-page")).toBeVisible();
  // The shipped catalog fills the models of the moment, four a page, and the
  // domains. The recommendations depend on the runner's memory: not asserted.
  const moment = appPage.getByTestId("models-of-the-moment");
  await expect(moment.getByTestId("catalog-model-card")).toHaveCount(4);
  await expect(appPage.getByTestId("domain-chip").first()).toBeVisible();
  // Nothing installed: no "Your models" section at all.
  await expect(appPage.getByTestId("installed-models")).toHaveCount(0);
});

// The seams the launcher arms for the engine of the run, in the order the
// startup check names them (SEAM_VARIABLES, backend/src/core/build_flags.py).
const ARMED_SEAMS = {
  llama:
    "ERUDI_MOCK_INFERENCE_ARGV, ERUDI_MOCK_EMBEDDER_ARGV, ERUDI_MOCK_CATALOG_URL, ERUDI_MOCK_KEYRING",
  mlx: "ERUDI_MOCK_MLX_SERVER, ERUDI_MOCK_MLX_EMBEDDER, ERUDI_MOCK_CATALOG_URL, ERUDI_MOCK_KEYRING",
};

test("the smoke build runs with its seams armed and no updater", async ({ appPage, e2e }) => {
  // The lifespan's startup check (backend/src/core/build_flags.py): the lock
  // of a smoke build is open and the launcher set the seams of this OS.
  const active = new RegExp(
    `^\\[WARNING\\] .* - inference mock active: ${ARMED_SEAMS[E2E_ENGINE]}$`,
    "m"
  );
  expect(new BackendLog(e2e.backendLog).textSince(0)).toMatch(active);
  // ERUDI_DISABLE_AUTOUPDATE in a smoke build: main never loads the updater.
  expect(fs.readFileSync(e2e.appLog, "utf8")).toContain(
    "Automatic updates are off: smoke build started with ERUDI_DISABLE_AUTOUPDATE=1"
  );
  const updater = await appPage.evaluate(() => window.updaterAPI.getState());
  expect(updater.available).toBe(false);
});

test("the boot left no ERROR in the backend log", ({ e2e }) => {
  // A fresh install boots clean. The end of the run scans the whole log again
  // (globalTeardown.js); this test names the boot in the job summary.
  const errors = new BackendLog(e2e.backendLog).errorsSince(0);
  expect(errors.map((r) => r.text)).toEqual([]);
});
