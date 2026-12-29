/**
 * chat: a conversation with a model installed through the app's download
 * path, answered by the inference mock (its directives script each turn,
 * tools/inference-mock/README.md). The answer streams into the window token
 * by token and the model's title names the conversation; Stop ends an answer
 * mid-stream, keeps what was written and closes the connection to the child;
 * a reload shows the thread from the database; a reasoning streams into a
 * strip that folds once the answer starts and comes back folded after a
 * reload. The header's settings icon opens the settings window on its Model
 * section, which offers to unload the model in memory, and the composer's "+"
 * menu offers the conversation's actions. The steps build on one another, in
 * one conversation.
 */
import {
  carrierText,
  startConversation,
  sendFromComposer,
  turnRequests,
} from "./helpers/conversation";
import { readJournal } from "./helpers/mockControl";
import { pollUntil } from "./helpers/poll";
import { provisionModel } from "./helpers/provision";
import { expect, test } from "./fixtures";

test.describe.configure({ mode: "serial" });

// The mock's answer to `[MOCK:tokens=N]`.
const tokens = (n) => Array.from({ length: n }, (_, i) => `tok${i + 1}`).join(" ");
// The mock's reasoning (`[MOCK:think]`).
const MOCK_REASONING = "Mock reasoning before the answer.";
// The mock's title.
const MOCK_TITLE = "Mock Title";

const FIRST = "Count with me, slowly [MOCK:tokens=40][MOCK:delay=200ms]";
const LONG = "Tell me a long story [MOCK:tokens=300][MOCK:delay=100ms]";
const THINK = "Think it over first [MOCK:think][MOCK:delay=500ms][MOCK:tokens=3]";

let model = null;
let conversationId = null;

const answers = (page) => page.locator('[data-testid="message"][data-sender="assistant"]');
const bubbleOf = (message) => message.getByTestId("message-bubble");
const conversation = (api) => api.get(`/conversations/${conversationId}`);
const rows = async (api) => (await conversation(api)).messages;

/** The stored rows once the last one is the answer to `question`. */
async function rowsAnswering(api, question) {
  return pollUntil(
    async () => {
      const all = await rows(api);
      const at = all.findIndex((r) => r.sender === "user" && r.content === question);
      return at >= 0 && all[at + 1]?.sender === "llm" && at + 2 === all.length ? all : null;
    },
    { timeoutMs: 20_000, what: `the stored answer to ${JSON.stringify(question)}` }
  );
}

test("a model installed through the download path", async ({ api }) => {
  model = await provisionModel(api);
  expect(model.local).toBe(1);
});

test("a first message streams its answer into the window token by token", async ({
  appPage,
  api,
  controlDir,
}) => {
  conversationId = await startConversation(appPage, model.id, FIRST);
  // Caught while it streams (40 tokens, 200 ms apart): some tokens are on
  // screen, not all of them, the message says it is still being written and
  // the composer offers Stop. One read of the window, so the four facts are
  // of the same moment; polled on a timer, never on animation frames (they
  // stop when the window is hidden or occluded).
  const midway = await appPage.waitForFunction(
    () => {
      const all = document.querySelectorAll('[data-testid="message"][data-sender="assistant"]');
      const last = all[all.length - 1];
      const text = last?.querySelector('[data-testid="message-bubble"]')?.textContent || "";
      if (!/\btok3\b/.test(text)) return null;
      const stop = Boolean(document.querySelector('[data-testid="composer-stop"]'));
      return { streaming: last.dataset.streaming, text, stop };
    },
    null,
    { timeout: 30_000, polling: 100 }
  );
  const seen = await midway.jsonValue();
  expect(seen.streaming).toBe("true");
  expect(seen.text).not.toContain("tok40");
  expect(seen.stop).toBe(true);

  const answer = answers(appPage).last();
  await expect(answer).toHaveAttribute("data-streaming", "false", { timeout: 30_000 });
  await expect(bubbleOf(answer)).toHaveText(tokens(40));
  await expect(appPage.getByTestId("composer-send")).toBeVisible();

  const stored = await rowsAnswering(api, FIRST);
  expect(stored.map((r) => [r.sender, r.content])).toEqual([
    ["user", FIRST],
    ["llm", tokens(40)],
  ]);
  // The window shows the stored rows once its turn settles.
  await expect(answer).toHaveAttribute("data-row-id", String(stored[1].id));
  // One request to the model for it (the journal also holds the other specs'
  // of the group).
  const turns = turnRequests(readJournal(controlDir)).filter((r) => carrierText(r.body) === FIRST);
  expect(turns).toHaveLength(1);
});

test("the model's title names the conversation, asked before the first answer", async ({
  appPage,
  api,
  controlDir,
}) => {
  const row = appPage.locator(
    `[data-testid="conversation-row"][data-conversation-id="${conversationId}"]`
  );
  await expect(row.getByTestId("conversation-row-name")).toHaveText(MOCK_TITLE);
  expect((await conversation(api)).name).toBe(MOCK_TITLE);
  // The title request goes first, so it never evicts the first answer's prefix:
  // the request to the model just before the first answer's is the title's.
  const requests = readJournal(controlDir).filter(
    (r) => !r.mock && r.event === "request" && ["title", "text"].includes(r.plan)
  );
  const first = requests.findIndex((r) => r.plan === "text" && carrierText(r.body) === FIRST);
  expect(first).toBeGreaterThan(0);
  expect(requests[first - 1].plan).toBe("title");
});

test("Stop ends an answer mid-stream, keeps what was written, and closes the child's stream", async ({
  appPage,
  api,
  controlDir,
}) => {
  await sendFromComposer(appPage, LONG);
  const answer = answers(appPage).last();
  await expect(bubbleOf(answer)).toContainText("tok5", { timeout: 30_000 });
  await expect(answer).toHaveAttribute("data-streaming", "true");
  await appPage.getByTestId("composer-stop").click();

  await expect(appPage.getByTestId("composer-send")).toBeVisible();
  await expect(answer).toHaveAttribute("data-streaming", "false");
  const stored = await rowsAnswering(api, LONG);
  const partial = stored.at(-1).content;
  // A prefix of the answer the mock was streaming, and only a prefix.
  expect(partial).toMatch(/^tok1( tok\d+)*$/);
  const written = partial.split(" ").length;
  expect(written).toBeGreaterThanOrEqual(5);
  expect(written).toBeLessThan(300);
  // The window shows exactly what was kept.
  await expect(answer).toHaveAttribute("data-row-id", String(stored.at(-1).id));
  await expect(bubbleOf(answer)).toHaveText(partial);
  await expect(answer).toHaveAttribute("data-interrupted", "false");

  // Erudi closed its connection to the child: the mock saw the stream end
  // from the client's side, before it had written everything.
  const closed = await pollUntil(
    () => {
      const journal = readJournal(controlDir);
      const request = turnRequests(journal).findLast((r) => carrierText(r.body) === LONG);
      return journal.find((r) => r.t >= request.t && r.event === "client_closed") || null;
    },
    { timeoutMs: 15_000, what: "the mock's client_closed record" }
  );
  expect(closed.plan).toBe("text");
  const finished = readJournal(controlDir).filter(
    (r) => r.event === "response" && r.plan === "text" && r.text === tokens(300)
  );
  expect(finished).toEqual([]);
});

test("a reload shows the thread from the database", async ({ appPage, api }) => {
  const stored = await rows(api);
  await appPage.reload();
  await expect(appPage.getByTestId("loading-screen")).toHaveCount(0, { timeout: 60_000 });
  await expect(appPage).toHaveURL(new RegExp(`#/erudi/conversations/${conversationId}$`));
  const messages = appPage.getByTestId("message");
  await expect(messages).toHaveCount(stored.length);
  for (const [i, row] of stored.entries()) {
    const message = messages.nth(i);
    await expect(message).toHaveAttribute("data-row-id", String(row.id));
    await expect(message).toHaveAttribute(
      "data-sender",
      row.sender === "user" ? "user" : "assistant"
    );
    await expect(bubbleOf(message)).toHaveText(row.content);
  }
});

test("a reasoning streams into a strip that folds once the answer starts, and stays after a reload", async ({
  appPage,
  api,
}) => {
  await sendFromComposer(appPage, THINK);
  // While the model reasons (5 chunks, 500 ms apart), before any answer: the
  // strip is open on it. Polled on a timer, like the read above.
  await appPage.waitForFunction(
    () => {
      const all = document.querySelectorAll('[data-testid="message"][data-sender="assistant"]');
      const last = all[all.length - 1];
      const strip = last?.querySelector('[data-testid="trace-strip"]');
      return last?.dataset.streaming === "true" && strip?.dataset.expanded === "true";
    },
    null,
    { timeout: 30_000, polling: 100 }
  );
  const answer = answers(appPage).last();
  await expect(answer).toHaveAttribute("data-streaming", "false", { timeout: 30_000 });
  const strip = answer.getByTestId("trace-strip");
  await expect(strip).toHaveAttribute("data-expanded", "false");
  await expect(strip).toHaveAttribute("data-steps", "1");
  // The answer holds the answer only, never the reasoning.
  await expect(bubbleOf(answer)).toHaveText(tokens(3));
  await strip.getByTestId("trace-strip-toggle").click();
  await expect(strip).toHaveAttribute("data-expanded", "true");
  await expect(strip.locator('[data-testid="trace-row"][data-kind="thinking"]')).toHaveText(
    MOCK_REASONING
  );

  const stored = await rowsAnswering(api, THINK);
  const reasoning = (stored.at(-1).trace || []).filter((e) => e.t === "thinking");
  expect(reasoning.map((e) => e.text).join("")).toBe(MOCK_REASONING);

  await appPage.reload();
  await expect(appPage.getByTestId("loading-screen")).toHaveCount(0, { timeout: 60_000 });
  const reloaded = answers(appPage).last();
  await expect(reloaded).toHaveAttribute("data-row-id", String(stored.at(-1).id));
  const kept = reloaded.getByTestId("trace-strip");
  await expect(kept).toHaveAttribute("data-expanded", "false");
  await kept.getByTestId("trace-strip-toggle").click();
  await expect(kept.locator('[data-testid="trace-row"][data-kind="thinking"]')).toHaveText(
    MOCK_REASONING
  );
});

test("the settings icon opens the settings window on its Model section, and the + menu offers the conversation's actions", async ({
  appPage,
}) => {
  await appPage.getByTestId("conversation-settings-button").click();
  const settings = appPage.getByRole("dialog");
  await expect(settings.getByTestId("conversation-settings-model-picker")).toContainText(
    model.name
  );
  // The model answered the last turn: it is in memory, and the window's Model
  // section offers to unload it.
  await expect(settings.getByTestId("conversation-settings-unload")).toContainText(model.name);
  await appPage.keyboard.press("Escape");
  await expect(appPage.getByRole("dialog")).toHaveCount(0);

  await appPage.getByTestId("plus-menu-button").click();
  const items = appPage.getByTestId("plus-menu").getByRole("menuitem");
  await expect(items).toHaveCount(4);
  expect(await items.evaluateAll((all) => all.map((item) => item.dataset.testid))).toEqual([
    "plus-menu-attach",
    "plus-menu-compact",
    "plus-menu-context",
    "plus-menu-export",
  ]);
  await appPage.keyboard.press("Escape");
  await expect(appPage.getByTestId("plus-menu")).toHaveCount(0);
});
