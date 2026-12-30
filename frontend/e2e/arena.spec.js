/**
 * arena: one prompt sent to two panels, each on its own model installed
 * through the app's download path. Each panel is an ephemeral conversation of
 * its own, answered by the conversations' path:
 *
 * - one panel's answer streams while the other's prompt waits, then the other
 *   streams while the first is complete (one model in memory at a time), and
 *   each turn ends on its `done`;
 * - a second prompt is sent with each panel's own history;
 * - a panel's settings window changes its conversation alone, the composer's
 *   commands run for every panel, and a narrow window puts the panels one
 *   under the other;
 * - a panel that pauses on a permission card lets the other one run; each card
 *   is answered for its own conversation, whose shell writes in its own work
 *   folder;
 * - the Arena's conversations are never listed, and a new comparison deletes
 *   them.
 */
import fs from "node:fs";
import path from "node:path";
import { carrierText, sendFromComposer, turnRequests } from "./helpers/conversation";
import { readJournal } from "./helpers/mockControl";
import { pollUntil } from "./helpers/poll";
import { provisionModel } from "./helpers/provision";
import { HF_FIXTURES } from "./helpers/hfFixtures";
import { expect, test } from "./fixtures";

test.describe.configure({ mode: "serial" });

const tokens = (n) => Array.from({ length: n }, (_, i) => `tok${i + 1}`).join(" ");
// Slow enough for each panel to be caught mid-stream (30 tokens, 200 ms apart).
const PROMPT = "Compare your answers [MOCK:tokens=30][MOCK:delay=200ms]";
const HISTORY = "And before that? [MOCK:echo-history]";
const COMMAND = "echo one > a.txt [MOCK:tool=bash][MOCK:tokens=2]";
const WAITING_FOR_APPROVAL = "[Waiting for the user's approval.]";
// Each wait on the panels' streams.
const STREAM_WAIT_MS = 30_000;

let models = [];
// The panels' conversations, in the panels' order.
let sides = [];

const panels = (page) => page.getByTestId("arena-panel");
const answers = (panel) => panel.locator('[data-testid="message"][data-sender="assistant"]');
const sidesOf = async (page) => [
  await panels(page).nth(0).getAttribute("data-conversation-id"),
  await panels(page).nth(1).getAttribute("data-conversation-id"),
];

/** The stored rows of a side once its last one answers `question` and no card waits. */
async function answered(api, id, question) {
  return pollUntil(
    async () => {
      const conversation = await api.get(`/conversations/${id}`);
      const rows = conversation.messages;
      const at = rows.findLastIndex((r) => r.sender === "user" && r.content === question);
      const last = rows.at(-1);
      const settled =
        last?.sender === "llm" && !String(last.content ?? "").includes(WAITING_FOR_APPROVAL);
      return at >= 0 && settled && !conversation.pending_approval ? rows : null;
    },
    { timeoutMs: STREAM_WAIT_MS, what: `the answer of conversation ${id}` }
  );
}

test("two models installed through the download path", async ({ api }) => {
  models = [await provisionModel(api), await provisionModel(api, { fixture: HF_FIXTURES.vision })];
  expect(new Set(models.map((m) => m.name)).size).toBe(2);
});

test("the Arena opens on two panels, one conversation and one model each", async ({
  appPage,
  api,
}) => {
  await appPage.getByTestId("loading-screen").waitFor({ state: "detached", timeout: 60_000 });
  await appPage.evaluate(() => {
    window.location.hash = "#/erudi/arena";
  });
  await expect(panels(appPage)).toHaveCount(2);
  await expect(appPage.getByTestId("composer-input")).toBeEnabled({ timeout: 15_000 });
  await expect
    .poll(async () => [
      await panels(appPage).nth(0).getAttribute("data-model"),
      await panels(appPage).nth(1).getAttribute("data-model"),
    ])
    .toEqual(expect.arrayContaining(models.map((m) => m.name)));
  sides = await sidesOf(appPage);
  expect(new Set(sides).size).toBe(2);
  for (const id of sides) {
    expect((await api.get(`/conversations/${id}`)).ephemeral).toBe(true);
  }
});

test("one prompt streams into each panel in turn, and each answer ends whole", async ({
  appPage,
  api,
  controlDir,
}) => {
  // Two looks at the window and the end of both answers, each its own bound
  // (the whole test measured at 14 s on a development machine).
  test.setTimeout(3 * STREAM_WAIT_MS + 30_000);
  await sendFromComposer(appPage, PROMPT);

  // One panel streams while the other has not started; then the other streams
  // while the first is complete. Each read is one look at the window, polled
  // on a timer; `streamingAt` null takes whichever panel streams.
  const lookAt = (streamingAt) =>
    appPage.waitForFunction(
      ({ streamingAt, last }) => {
        const texts = [...document.querySelectorAll('[data-testid="arena-panel"]')].map((panel) => {
          const all = panel.querySelectorAll('[data-testid="message"][data-sender="assistant"]');
          const bubble = all[all.length - 1]?.querySelector('[data-testid="message-bubble"]');
          return bubble?.textContent.trim() || "";
        });
        if (texts.length !== 2) return null;
        const midway = (text) => /\btok3\b/.test(text) && !text.includes(last);
        const at = streamingAt ?? texts.findIndex(midway);
        return at >= 0 && midway(texts[at]) ? { at, texts } : null;
      },
      { streamingAt, last: "tok30" },
      { timeout: STREAM_WAIT_MS, polling: 100 }
    );
  const first = await (await lookAt(null)).jsonValue();
  expect(first.texts[1 - first.at]).toBe("");
  await expect(
    panels(appPage)
      .nth(1 - first.at)
      .getByTestId("queued-message")
  ).toHaveCount(1);
  const second = await (await lookAt(1 - first.at)).jsonValue();
  expect(second.texts[first.at]).toBe(tokens(30));

  // Both done: the composer is back on Send, each panel holds its whole answer.
  await expect(appPage.getByTestId("composer-stop")).toHaveCount(0, { timeout: STREAM_WAIT_MS });
  for (let i = 0; i < 2; i += 1) {
    const answer = answers(panels(appPage).nth(i)).last();
    await expect(answer).toHaveAttribute("data-error", "false");
    await expect(answer.getByTestId("message-bubble")).toHaveText(tokens(30));
    const rows = await answered(api, sides[i], PROMPT);
    expect(rows.map((r) => r.content)).toEqual([PROMPT, tokens(30)]);
  }

  // The model received the prompt twice, once from each panel.
  const asked = turnRequests(readJournal(controlDir)).filter((r) => carrierText(r.body) === PROMPT);
  expect(asked).toHaveLength(2);
});

test("the next prompt goes out with each panel's history", async ({ appPage, api }) => {
  await sendFromComposer(appPage, HISTORY);
  for (const id of sides) {
    const rows = await answered(api, id, HISTORY);
    expect(rows).toHaveLength(4);
    // The mock quotes the request it received: the first exchange is in it.
    expect(rows.at(-1).content).toContain("Compare your answers");
    expect(rows.at(-1).content).toContain(tokens(30));
  }
  await expect(answers(panels(appPage).nth(1))).toHaveCount(2);
});

test("a panel's settings are its own, the composer's commands are every panel's", async ({
  appPage,
  api,
}) => {
  const efforts = async () =>
    (await Promise.all(sides.map((id) => api.get(`/conversations/${id}`)))).map(
      (conversation) => conversation.reasoning_effort
    );
  const dialog = appPage.getByRole("dialog");
  const effort = dialog.getByRole("slider").first();
  const close = async () => {
    await appPage.keyboard.press("Escape");
    await expect(dialog).toHaveCount(0);
  };
  const before = await efforts();
  await panels(appPage).nth(0).getByTestId("conversation-settings-button").click();
  await effort.fill("1");
  await expect.poll(efforts).toEqual(["low", before[1]]);
  await close();

  await sendFromComposer(appPage, "/effort");
  await effort.fill("3");
  await expect.poll(efforts).toEqual(["high", "high"]);
  await close();

  await sendFromComposer(appPage, "/context");
  for (let i = 0; i < 2; i += 1) {
    await expect(panels(appPage).nth(i).getByTestId("context-usage")).toBeVisible();
  }

  await sendFromComposer(appPage, "/compact");
  await dialog.getByTestId("compact-dialog-confirm").click();
  for (let i = 0; i < 2; i += 1) {
    await expect(panels(appPage).nth(i).getByTestId("compaction-separator")).toBeVisible({
      timeout: STREAM_WAIT_MS,
    });
  }
  await expect(appPage.getByTestId("composer-input")).toBeEnabled();
});

test("the panels never overlap, side by side or one under the other", async ({ appPage }) => {
  const session = await appPage.context().newCDPSession(appPage);
  const boxesAt = async (width) => {
    await session.send("Emulation.setDeviceMetricsOverride", {
      width,
      height: 800,
      deviceScaleFactor: 1,
      mobile: false,
    });
    return [await panels(appPage).nth(0).boundingBox(), await panels(appPage).nth(1).boundingBox()];
  };
  try {
    const [left, right] = await boxesAt(1280);
    expect(right.y).toBe(left.y);
    expect(right.x).toBeGreaterThanOrEqual(left.x + left.width);
    const [above, below] = await boxesAt(700);
    expect(below.x).toBe(above.x);
    expect(below.y).toBeGreaterThanOrEqual(above.y + above.height);
  } finally {
    await session.send("Emulation.clearDeviceMetricsOverride");
    await session.detach();
  }
});

test("a panel waiting on its card lets the other run, each in its own work folder", async ({
  appPage,
  api,
}) => {
  test.setTimeout(3 * STREAM_WAIT_MS);
  const rule = (decision) =>
    api.put("/permissions/", { rules: [{ tool_key: "files.create", decision }] });
  await rule("ask");
  try {
    await sendFromComposer(appPage, COMMAND);
    // The second panel reaches its own card while the first one's waits.
    const card = (i) => panels(appPage).nth(i).getByTestId("approval-card");
    await expect(card(0)).toBeVisible({ timeout: STREAM_WAIT_MS });
    await expect(card(1)).toBeVisible({ timeout: STREAM_WAIT_MS });
    await expect(appPage.getByTestId("composer-send")).toBeDisabled();

    await card(0).getByTestId("approval-allow-once").click();
    expect((await answered(api, sides[0], COMMAND)).at(-1).content).toBe(tokens(2));
    // One card answered: the other panel's still waits.
    await expect(card(1)).toBeVisible();
    await card(1).getByTestId("approval-refuse").click();
    await answered(api, sides[1], COMMAND);

    const [allowed, refused] = await Promise.all(
      sides.map((id) => api.get(`/conversations/${id}/workdir`))
    );
    expect(allowed.path).not.toBe(refused.path);
    expect(fs.readFileSync(path.join(allowed.path, "a.txt"), "utf8")).toBe("one\n");
    expect(fs.existsSync(path.join(refused.path, "a.txt"))).toBe(false);
  } finally {
    await rule("allow");
  }
});

test("the panels are listed nowhere, and a new comparison deletes them", async ({
  appPage,
  api,
}) => {
  const listed = async () => (await api.get("/conversations/")).map((c) => String(c.id));
  for (const id of sides) {
    expect(await listed()).not.toContain(id);
    await expect(
      appPage.locator(`[data-testid="conversation-row"][data-conversation-id="${id}"]`)
    ).toHaveCount(0);
  }
  const folder = (await api.get(`/conversations/${sides[0]}/workdir`)).path;

  await appPage.getByTestId("arena-new-comparison").click();
  await expect(appPage.getByTestId("message")).toHaveCount(0);
  await expect(appPage.getByTestId("composer-input")).toBeEnabled({ timeout: 15_000 });
  const next = await sidesOf(appPage);
  expect(next.some((id) => sides.includes(id))).toBe(false);
  await pollUntil(async () => (fs.existsSync(folder) ? null : true), {
    timeoutMs: 15_000,
    what: "the work folder of the previous comparison to go",
  });
});
