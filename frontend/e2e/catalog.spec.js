/**
 * catalog: the model catalog published between two launches (#403). The first
 * launch finds nothing published: it keeps the catalog it ships with and says
 * so without a warning. A catalog is then published on the mock; the second
 * launch picks it up in the background, a few seconds after its start, shows
 * it on the Models page and keeps the installed model, which the new catalog
 * does not list. The page then recommends that catalog's ranked model, small
 * enough for any runner, and warns before the download of one no runner holds.
 * The switch in Settings turns the refresh off and is saved.
 */
import { BackendLog } from "./helpers/backendLog";
import { catalogRow, publishCatalog, RELEASES } from "./helpers/catalog";
import { readE2eEnvironment } from "./helpers/environment";
import { hfRequests } from "./helpers/hfFixtures";
import { localeText, windowLanguage } from "./helpers/locales";
import { readJournal } from "./helpers/mockControl";
import { keepForRelaunch, keptFromFirstLaunch, onLaunch } from "./helpers/relaunch";
import { expect, test } from "./fixtures";

const KEPT = "catalog";
const PUBLISHED = catalogRow("Erudi E2E Published", "erudi-e2e/Published");
const rankedRow = (name, link, { param_size, position }) => ({
  ...catalogRow(name, link),
  param_size,
  catalog_facts: {
    base_repo: link,
    family: "Qwen",
    kind: "general",
    release_date: "2026-12-01T00:00:00+00:00",
    ranking: { position },
  },
});
const TOO_BIG = rankedRow("Erudi E2E Too Big", "erudi-e2e/Too-Big", {
  param_size: 5000,
  position: 1,
});
const RANKED = rankedRow("Erudi E2E Ranked", "erudi-e2e/Ranked", { param_size: 0.5, position: 2 });
const GENERAL = [PUBLISHED, TOO_BIG, RANKED];
// The two releases are model-update.spec.js's.
const ROWS = [...GENERAL, RELEASES.older, RELEASES.newer];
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

    publishCatalog(controlDir, { sequence: Math.floor(Date.now() / 1000), rows: ROWS });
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
      .poll(async () => (await api.get("/llms/remote")).map((m) => m.link).sort(), REFRESH)
      .toEqual(ROWS.map((row) => row.link).sort());
    expect(manifestRequests(controlDir)).toBe(asked + 1);
    expect((await api.get("/llms/local")).map((m) => m.id)).toContain(model.id);

    // This one carries no catalog facts, so only its domain lists it.
    await open(appPage, "models");
    await expect(appPage.getByTestId("domain-chip")).toHaveCount(2);
    const chip = appPage.locator(
      `[data-testid="domain-chip"][data-domain="${PUBLISHED.category}"]`
    );
    await chip.click();
    const cards = appPage.getByTestId("domain-models").getByTestId("catalog-model-card");
    await expect(cards).toHaveCount(GENERAL.length);
    await expect(
      appPage.getByTestId("domain-models").locator(`[data-link="${PUBLISHED.link}"]`)
    ).toBeVisible();
    await appPage.getByTestId("hf-search-clear").click();
  });

  test("CH-C1 the page recommends the best ranked model that runs on this computer", async ({
    appPage,
  }) => {
    // The first of the ranking is too big for any runner: it is a model of the
    // moment, where the recommended one is not repeated.
    const card = (section) => appPage.getByTestId(section).getByTestId("catalog-model-card");
    await expect(card("recommendations")).toHaveAttribute("data-link", RANKED.link);
    await expect(card("models-of-the-moment")).toHaveCount(1);
    await expect(card("models-of-the-moment")).toHaveAttribute("data-link", TOO_BIG.link);
  });

  test("CH-C2 a model too big for this computer is warned about, the recommended one named", async ({
    appPage,
  }) => {
    const moment = appPage.getByTestId("models-of-the-moment");
    await moment.getByTestId("catalog-model-download").click();
    const dialog = appPage.getByRole("dialog");
    await expect(dialog).toHaveAttribute("data-variant", "too-big");
    await expect(dialog).toContainText(TOO_BIG.name);
    await expect(dialog).toContainText(RANKED.name);
    await expect(appPage.getByTestId("confirmation-cancel")).toBeFocused();
    await appPage.keyboard.press("Enter");
    await expect(dialog).toHaveCount(0);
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
