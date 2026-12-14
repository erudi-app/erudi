/**
 * arena: one prompt sent to two panels, each on its own model installed
 * through the app's download path. Both panels post the prompt at once and the
 * backend answers them one after the other (one engine, one child at a time;
 * whichever request takes the generation lock first goes first): one panel's
 * answer streams while the other waits, then the other streams while the first
 * is complete, and each
 * panel's request to the backend ends normally: its NDJSON stream (no `done`
 * event: the Arena's stream ends when its answer does) carries the whole
 * answer and no error. The Arena as it is: no history, nothing stored.
 */
import { carrierText, turnRequests } from "./helpers/conversation";
import { readJournal } from "./helpers/mockControl";
import { pollUntil } from "./helpers/poll";
import { provisionModel } from "./helpers/provision";
import { HF_FIXTURES } from "./helpers/hfFixtures";
import { expect, test } from "./fixtures";

test.describe.configure({ mode: "serial" });

const tokens = (n) => Array.from({ length: n }, (_, i) => `tok${i + 1}`).join(" ");
// Slow enough for each panel to be caught mid-stream (30 tokens, 200 ms apart).
const PROMPT = "Compare your answers [MOCK:tokens=30][MOCK:delay=200ms]";
const ARENA_QUERY = /\/erudi\/arena\/(\d+)\/query$/;
// Each wait on the panels' streams.
const STREAM_WAIT_MS = 30_000;

let models = [];

const panels = (page) => page.getByTestId("arena-panel");

test("two models installed through the download path", async ({ api }) => {
  models = [await provisionModel(api), await provisionModel(api, { fixture: HF_FIXTURES.vision })];
  expect(new Set(models.map((m) => m.name)).size).toBe(2);
});

test("the Arena opens on two panels, one per model", async ({ appPage }) => {
  await appPage.getByTestId("loading-screen").waitFor({ state: "detached", timeout: 60_000 });
  await appPage.evaluate(() => {
    window.location.hash = "#/erudi/arena";
  });
  await expect(panels(appPage)).toHaveCount(2);
  // Read again once the Arena has the models: its panels take the first two.
  await expect
    .poll(async () => [
      await panels(appPage).nth(0).getAttribute("data-model"),
      await panels(appPage).nth(1).getAttribute("data-model"),
    ])
    .toEqual(expect.arrayContaining(models.map((m) => m.name)));
});

test("one prompt streams into each panel in turn, and each stream ends whole", async ({
  appPage,
  controlDir,
}) => {
  // Two looks at the window and the end of both answers, each its own bound
  // (the whole test measured at 14 s on a development machine).
  test.setTimeout(3 * STREAM_WAIT_MS + 30_000);
  // Each panel's request to the backend, read once its stream has ended.
  const streams = [];
  const onResponse = (response) => {
    const match = ARENA_QUERY.exec(new URL(response.url()).pathname);
    if (match) {
      streams.push({ llmId: Number(match[1]), status: response.status(), body: response.text() });
    }
  };
  appPage.on("response", onResponse);
  try {
    const box = appPage.getByTestId("composer-input");
    await box.fill(PROMPT);
    await box.press("Enter");

    // One panel streams while the other has not started; then the other
    // streams while the first is complete. Each read is one look at the
    // window, polled on a timer; `streamingAt` null takes whichever panel
    // streams.
    const lookAt = (streamingAt) =>
      appPage.waitForFunction(
        ({ streamingAt, last }) => {
          const answers = [...document.querySelectorAll('[data-testid="arena-panel"]')].map(
            (panel) => {
              const all = panel.querySelectorAll(
                '[data-testid="arena-message"][data-role="assistant"]'
              );
              const bubble = all[all.length - 1]?.querySelector(
                '[data-testid="arena-message-bubble"]'
              );
              return bubble?.textContent.trim() || "";
            }
          );
          if (answers.length !== 2) return null;
          const midway = (text) => /\btok3\b/.test(text) && !text.includes(last);
          const at = streamingAt ?? answers.findIndex(midway);
          return at >= 0 && midway(answers[at]) ? { at, answers } : null;
        },
        { streamingAt, last: "tok30" },
        { timeout: STREAM_WAIT_MS, polling: 100 }
      );
    const first = await (await lookAt(null)).jsonValue();
    expect(first.answers[1 - first.at]).toBe("");
    const second = await (await lookAt(1 - first.at)).jsonValue();
    expect(second.answers[first.at]).toBe(tokens(30));

    // Both done: the composer is back on Send, each panel holds its whole answer.
    await expect(appPage.getByTestId("composer-send")).toBeVisible({ timeout: STREAM_WAIT_MS });
    for (let i = 0; i < 2; i += 1) {
      const answer = panels(appPage)
        .nth(i)
        .locator('[data-testid="arena-message"][data-role="assistant"]')
        .last();
      await expect(answer).toHaveAttribute("data-error", "false");
      await expect(answer.getByTestId("arena-message-bubble")).toHaveText(tokens(30));
    }

    // Two requests to the backend, one per model, each read to its end: the
    // whole answer, and no error event.
    await pollUntil(() => (streams.length === 2 ? true : null), {
      timeoutMs: 15_000,
      what: "the two Arena streams",
    });
    expect(new Set(streams.map((s) => s.llmId))).toEqual(new Set(models.map((m) => m.id)));
    for (const stream of streams) {
      const events = (await stream.body)
        .split("\n")
        .filter((line) => line.trim())
        .map((line) => JSON.parse(line));
      expect(stream.status).toBe(200);
      expect(events.filter((e) => e.t === "error")).toEqual([]);
      const text = events
        .filter((e) => e.t === "answer")
        .map((e) => e.text)
        .join("");
      expect(text).toBe(tokens(30));
    }
  } finally {
    appPage.off("response", onResponse);
  }

  // The model received the prompt twice, once from each panel, and answered
  // both in full.
  const journal = readJournal(controlDir);
  const asked = turnRequests(journal).filter((r) => carrierText(r.body) === PROMPT);
  expect(asked).toHaveLength(2);
  const answered = journal.filter(
    (r) => r.event === "response" && r.plan === "text" && r.text === tokens(30)
  );
  expect(answered.length).toBeGreaterThanOrEqual(2);
});
