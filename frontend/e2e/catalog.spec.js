/**
 * catalog: the model catalog published between two launches (#403). The first
 * launch finds nothing published: it keeps the catalog it ships with and says
 * so without a warning. A catalog is then published on the mock; the second
 * launch picks it up in the background, a few seconds after its start, shows
 * it on the Models page and keeps the installed model, which the new catalog
 * does not list. The switch in Settings turns the refresh off and is saved.
 */
import { BackendLog } from "./helpers/backendLog";
import { catalogRow, publishCatalog } from "./helpers/catalog";
import { readE2eEnvironment } from "./helpers/environment";
import { hfRequests } from "./helpers/hfFixtures";
import { localeText, windowLanguage } from "./helpers/locales";
import { readJournal } from "./helpers/mockControl";
import { keepForRelaunch, keptFromFirstLaunch, onLaunch } from "./helpers/relaunch";
import { expect, test } from "./fixtures";

const KEPT = "catalog";
const PUBLISHED = catalogRow("Erudi E2E Published", "erudi-e2e/Published");
// The first check comes ten seconds after the start.
const REFRESH = { timeout: 40_000 };
const launch = readE2eEnvironment(process.env);

const manifestRequests = (controlDir) =>
  hfRequests(readJournal(controlDir), "/catalog/catalog-manifest.signed").length;

async function open(page, route) {
  await page.getByTestId("loading-screen").waitFor({ state: "detached", timeout: 60_000 });
  await page.evaluate((hash) => {
    window.location.hash = hash;
  }, `#/erudi/${route}`);
}

onLaunch(launch, 1, () => {
  test("with nothing published, the app keeps the catalog it ships with", async ({
    api,
    controlDir,
    e2e,
  }) => {
    await expect.poll(() => manifestRequests(controlDir), REFRESH).toBeGreaterThan(0);
    await expect
      .poll(() => new BackendLog(e2e.backendLog).textSince(0))
      .toContain("No newer model catalog could be fetched, keeping the one in use: HTTP 404");
    const shipped = await api.get("/llms/remote");
    expect(shipped.length).toBeGreaterThan(1);

    publishCatalog(controlDir, { sequence: Math.floor(Date.now() / 1000), rows: [PUBLISHED] });
    keepForRelaunch(e2e.dataRoot, KEPT, { asked: manifestRequests(controlDir) });
  });
});

onLaunch(launch, 2, () => {
  test("the catalog published since is picked up, the installed model stays", async ({
    appPage,
    api,
    controlDir,
    e2e,
  }) => {
    const { asked } = keptFromFirstLaunch(e2e.dataRoot, KEPT);
    const { model } = keptFromFirstLaunch(e2e.dataRoot, "persistence");
    await expect
      .poll(async () => (await api.get("/llms/remote")).map((m) => m.link), REFRESH)
      .toEqual([PUBLISHED.link]);
    expect(manifestRequests(controlDir)).toBe(asked + 1);
    expect((await api.get("/llms/local")).map((m) => m.id)).toContain(model.id);

    await open(appPage, "models");
    await expect(
      appPage.getByTestId("catalog-model-card").filter({ hasText: PUBLISHED.name }).first()
    ).toBeVisible();
  });

  test("the switch turns the refresh off and is saved", async ({ appPage, api }) => {
    await open(appPage, "settings");
    const name = localeText(
      await windowLanguage(appPage),
      "settings:updatePreferences.catalog.label"
    );
    const toggle = appPage.getByRole("switch", { name });
    await expect(toggle).toHaveAttribute("aria-checked", "true");
    await toggle.click();
    await expect(toggle).toHaveAttribute("aria-checked", "false");
    await expect
      .poll(async () => (await api.get("/user_settings/")).catalog_refresh_enabled)
      .toBe(false);
  });
});
