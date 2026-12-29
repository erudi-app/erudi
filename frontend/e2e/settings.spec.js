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
 * leaves (a processor-only machine has nothing to choose). Under the launcher
 * every OS runs the processor engine (`ERUDI_FORCE_CPU=1` unless the caller
 * sets it), so these steps run there; a run that leaves a Mac on its Apple
 * silicon engine (the caller sets `ERUDI_FORCE_CPU` empty) has no Inference
 * engine card at all, and skips them.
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
// The restart's waits below: its app log lines, the health, the card.
const RESTART_SECONDS = 45 + 15 + 30;
const launch = readE2eEnvironment(process.env);

async function openSettings(page) {
  await page.getByTestId("loading-screen").waitFor({ state: "detached", timeout: 60_000 });
  await page.evaluate(() => {
    window.location.hash = "#/erudi/settings";
  });
  await expect(page.getByTestId("settings-title")).toBeVisible();
}

/**
 * The idle delay the engine applied last (`Idle unload delay: N min`), among
 * the backend log's lines written from `mark` (a byte offset, `BackendLog.mark`).
 */
function lastIdleDelay(e2e, mark = 0) {
  const lines = new BackendLog(e2e.backendLog)
    .textSince(mark)
    .match(/\] Idle unload delay: [^\r\n]*/g);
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
    // The second launch reads only what comes after this line: its own start.
    keepForRelaunch(e2e.dataRoot, KEPT, {
      ...keptFromFirstLaunch(e2e.dataRoot, KEPT),
      logMark: new BackendLog(e2e.backendLog).mark(),
    });
  });

  test("on the processor, the Inference engine card shows once the processor is pinned", async ({
    appPage,
    api,
    e2e,
  }) => {
    test.skip((await runningEngine(api)) === "mlx", NO_ENGINE_CARD);
    // Left on Automatic, a processor-only machine has nothing to choose.
    expect((await api.get("/user_settings/")).inference_backend).toBe("auto");
    await expect(appPage.getByTestId("settings-language")).toBeEnabled();
    await expect(appPage.getByTestId("settings-inference-backend")).toHaveCount(0);

    // Pinned to the processor (what the graphics-card dialog's choice saves,
    // which only a CUDA machine shows): the card is the way back.
    await api.put("/user_settings/", { inference_backend: "cpu" });
    await appPage.reload();
    await openSettings(appPage);
    await expect(appPage.getByTestId("settings-inference-backend")).toHaveValue("cpu");
    expect((await api.get("/user_settings/")).inference_backend).toBe("cpu");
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
    // The new backend applied the saved delay when it started: read after the
    // first launch's own line, so only this launch's start answers.
    const { logMark } = keptFromFirstLaunch(e2e.dataRoot, KEPT);
    expect(lastIdleDelay(e2e, logMark)).toMatch(new RegExp(`: ${IDLE_MINUTES} min$`));
  });

  test("Processor only comes back, and Automatic restarts the backend", async ({
    appPage,
    api,
    e2e,
    sessionToken,
  }) => {
    const { pinned } = keptFromFirstLaunch(e2e.dataRoot, KEPT);
    test.skip(!pinned, NO_ENGINE_CARD);
    // The restart's own bounds: its app log lines, the new backend's health,
    // the card's re-read (measured at under 2 s on a development machine).
    test.setTimeout(RESTART_SECONDS * 1000 + 30_000);
    const card = appPage.getByTestId("settings-inference-backend");
    await expect(card).toHaveValue("cpu");
    expect((await api.get("/user_settings/")).inference_backend).toBe("cpu");

    const before = currentBackendUrl(e2e);
    const logStart = fs.statSync(e2e.appLog).size;
    await card.selectOption("auto");

    // Main stops the backend and starts a new one, which says it is ready.
    const restarted = await pollUntil(
      () => {
        // A byte offset: sliced as bytes, then read as text.
        const text = fs.readFileSync(e2e.appLog).subarray(logStart).toString("utf8");
        const at = text.indexOf("Renderer requested a backend restart.");
        return at >= 0 && /Backend reported ready on port \d+/.test(text.slice(at)) ? true : null;
      },
      { timeoutMs: 45_000, what: "the backend's restart in the app log" }
    );
    expect(restarted).toBe(true);
    // The restarted backend takes the launch's token: one per app launch.
    const fresh = createBackendApi(currentBackendUrl(e2e), { sessionToken });
    await expect
      .poll(async () => (await fresh.get("/health/")).status, { timeout: 15_000 })
      .toBe("ok");
    expect((await fresh.get("/user_settings/")).inference_backend).toBe("auto");
    // Re-read after the restart: on Automatic the processor-only machine has
    // nothing to choose, and the card leaves.
    await expect(card).toHaveCount(0, { timeout: 30_000 });
    test.info().annotations.push({
      type: "backend",
      description: `restarted: ${before} -> ${currentBackendUrl(e2e)}`,
    });
  });
});
