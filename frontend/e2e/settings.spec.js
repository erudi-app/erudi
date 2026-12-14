/**
 * settings: what the Settings page changes, at once and across a relaunch.
 * On the first launch the interface language is switched (the page's own
 * words change, read from the locale files) and the idle unload delay set to
 * 15 minutes (the running engine takes it at once); both are saved. On a
 * machine whose engine runs on the processor the Inference engine card shows
 * only once the processor is pinned (the state a graphics card the app could
 * not drive leaves). On the second launch, on the same data root, the language
 * and the delay come back, the card is still there on Processor only, and
 * switching back to Automatic restarts the backend, after which the card
 * leaves (a processor-only machine has nothing to choose). The Apple silicon
 * engine has no Inference engine card at all: those steps are skipped there.
 */
import fs from "node:fs";
import { createBackendApi } from "./helpers/backendApi";
import { BackendLog } from "./helpers/backendLog";
import { currentBackendUrl, readE2eEnvironment } from "./helpers/environment";
import { localeText, windowLanguage } from "./helpers/locales";
import { pollUntil } from "./helpers/poll";
import { keepForRelaunch, keptFromFirstLaunch, onLaunch } from "./helpers/relaunch";
import { expect, test } from "./fixtures";

test.describe.configure({ mode: "serial" });

const KEPT = "settings";
const IDLE_MINUTES = 15;
const NO_ENGINE_CARD =
  "the Apple silicon engine has no processor alternative: Settings shows no Inference engine card";
const launch = readE2eEnvironment(process.env);

async function openSettings(page) {
  await page.getByTestId("loading-screen").waitFor({ state: "detached", timeout: 60_000 });
  await page.evaluate(() => {
    window.location.hash = "#/erudi/settings";
  });
  await expect(page.getByTestId("settings-title")).toBeVisible();
}

/** The idle delay the engine applied last (`Idle unload delay: N min`). */
function lastIdleDelay(e2e) {
  const lines = new BackendLog(e2e.backendLog).textSince(0).match(/\] Idle unload delay: [^\n]*/g);
  return lines ? lines.at(-1) : null;
}

async function runningEngine(api) {
  return (await api.get("/hardware/app_startup")).backend_type;
}

onLaunch(launch, 1, () => {
  test("the language switches the interface at once and is saved", async ({
    appPage,
    api,
    e2e,
  }) => {
    await openSettings(appPage);
    const before = await windowLanguage(appPage);
    const language = before === "fr" ? "es" : "fr";
    await expect(appPage.getByTestId("settings-title")).toHaveText(
      localeText(before, "settings:title")
    );

    await appPage.getByTestId("settings-language").selectOption(language);
    await expect.poll(() => windowLanguage(appPage)).toBe(language);
    await expect(appPage.getByTestId("settings-title")).toHaveText(
      localeText(language, "settings:title")
    );
    await expect(appPage.getByTestId("settings-language")).toHaveValue(language);
    await expect.poll(async () => (await api.get("/user_settings/")).language).toBe(language);
    keepForRelaunch(e2e.dataRoot, KEPT, { language });
  });

  test("the idle unload delay applies to the running engine at once and is saved", async ({
    appPage,
    api,
    e2e,
  }) => {
    const select = appPage.getByTestId("settings-idle-unload");
    await expect(select).toHaveValue("5");
    await select.selectOption(String(IDLE_MINUTES));
    await expect(select).toHaveValue(String(IDLE_MINUTES));
    await expect
      .poll(async () => (await api.get("/user_settings/")).idle_unload_minutes)
      .toBe(IDLE_MINUTES);
    await expect.poll(() => lastIdleDelay(e2e)).toMatch(new RegExp(`: ${IDLE_MINUTES} min$`));
  });

  test("on the processor, the Inference engine card shows once the processor is pinned", async ({
    appPage,
    api,
    e2e,
  }) => {
    const engine = await runningEngine(api);
    test.skip(engine === "mlx", NO_ENGINE_CARD);
    expect(engine).toBe("cpu");
    // Left on Automatic, a processor-only machine has nothing to choose.
    await expect(appPage.getByTestId("settings-language")).toBeEnabled();
    await expect(appPage.getByTestId("settings-inference-backend")).toHaveCount(0);

    // Pinned to the processor (what the graphics-card dialog's choice saves,
    // which only a CUDA machine shows): the card is the way back.
    await api.put("/user_settings/", { inference_backend: "cpu" });
    await appPage.reload();
    await openSettings(appPage);
    await expect(appPage.getByTestId("settings-inference-backend")).toHaveValue("cpu");
    keepForRelaunch(e2e.dataRoot, KEPT, {
      ...keptFromFirstLaunch(e2e.dataRoot, KEPT),
      pinned: true,
    });
  });
});

onLaunch(launch, 2, () => {
  test("the language chosen comes back after the relaunch", async ({ appPage, api, e2e }) => {
    const { language } = keptFromFirstLaunch(e2e.dataRoot, KEPT);
    await openSettings(appPage);
    await expect.poll(() => windowLanguage(appPage)).toBe(language);
    await expect(appPage.getByTestId("settings-title")).toHaveText(
      localeText(language, "settings:title")
    );
    await expect(appPage.getByTestId("settings-language")).toHaveValue(language);
    expect((await api.get("/user_settings/")).language).toBe(language);
  });

  test("the idle unload delay comes back, applied at start", async ({ appPage, api, e2e }) => {
    await expect(appPage.getByTestId("settings-idle-unload")).toHaveValue(String(IDLE_MINUTES));
    expect((await api.get("/user_settings/")).idle_unload_minutes).toBe(IDLE_MINUTES);
    // The new backend applied the saved delay when it started.
    expect(lastIdleDelay(e2e)).toMatch(new RegExp(`: ${IDLE_MINUTES} min$`));
  });

  test("Processor only comes back, and Automatic restarts the backend", async ({
    appPage,
    api,
    e2e,
  }) => {
    const { pinned } = keptFromFirstLaunch(e2e.dataRoot, KEPT);
    test.skip(!pinned, NO_ENGINE_CARD);
    const card = appPage.getByTestId("settings-inference-backend");
    await expect(card).toHaveValue("cpu");
    expect((await api.get("/user_settings/")).inference_backend).toBe("cpu");

    const before = currentBackendUrl(e2e);
    const logStart = fs.statSync(e2e.appLog).size;
    await card.selectOption("auto");

    // Main stops the backend and starts a new one, which says it is ready.
    const restarted = await pollUntil(
      () => {
        const text = fs.readFileSync(e2e.appLog, "utf8").slice(logStart);
        const at = text.indexOf("Renderer requested a backend restart.");
        return at >= 0 && /Backend reported ready on port \d+/.test(text.slice(at)) ? true : null;
      },
      { timeoutMs: 90_000, what: "the backend's restart in the app log" }
    );
    expect(restarted).toBe(true);
    const fresh = createBackendApi(currentBackendUrl(e2e));
    await expect
      .poll(async () => (await fresh.get("/health/")).status, { timeout: 30_000 })
      .toBe("ok");
    expect((await fresh.get("/user_settings/")).inference_backend).toBe("auto");
    expect(await runningEngine(fresh)).toBe("cpu");
    // Re-read after the restart: on Automatic the processor-only machine has
    // nothing to choose, and the card leaves.
    await expect(card).toHaveCount(0, { timeout: 60_000 });
    test.info().annotations.push({
      type: "backend",
      description: `restarted: ${before} -> ${currentBackendUrl(e2e)}`,
    });
  });
});
