/**
 * errors: turns that fail on purpose, each in a conversation of its own.
 * The child answers "out of memory" (`[MOCK:error=oom]`): the window shows
 * the app's own failure sentence with the cause behind Details, and the next
 * message is answered cleanly (the mock keeps no state: the failed message is
 * no longer the one it reads). The engine refuses a prompt over its window
 * (`[MOCK:error=overflow]`): the window says the conversation no longer fits,
 * with the engine's own numbers. A hold nobody releases: the mock cuts the
 * connection after 90 s and the turn ends in error. Each test allows exactly
 * the ERROR record its failure leaves, for its own conversation.
 *
 * The overflow runs on the llama.cpp engines only: the mock reproduces
 * llama-server's `exceed_context_size_error`, and mlx_vlm reports an overflow
 * as a text detail the mock does not reproduce (tools/inference-mock/README.md).
 */
import { childOutOfMemoryError, holdTimeoutError } from "./helpers/backendLog";
import {
  carrierText,
  plainNumbers,
  sendFromComposer,
  startConversation,
  turnRequests,
} from "./helpers/conversation";
import { E2E_ENGINE } from "./helpers/hfFixtures";
import { localeText, windowLanguage } from "./helpers/locales";
import { readJournal, waitForHold } from "./helpers/mockControl";
import { pollUntil } from "./helpers/poll";
import { provisionModel } from "./helpers/provision";
import { expect, test } from "./fixtures";

test.describe.configure({ mode: "serial" });

const tokens = (n) => Array.from({ length: n }, (_, i) => `tok${i + 1}`).join(" ");
// The app's sentence for a turn that failed for no reason it can name, in the
// window's language (a first launch speaks the OS locale's).
const generationFailed = async (page) =>
  localeText(await windowLanguage(page), "chat:errors.generationFailed");
// The mock holds an unreleased answer this long before it cuts the connection.
const HOLD_TIMEOUT_MS = 90_000;

let model = null;
// The conversation each test fails a turn in, known before the test's log
// window settles (the allowlist reads it then).
const conversations = {};

const answers = (page) => page.locator('[data-testid="message"][data-sender="assistant"]');
const bubbleOf = (message) => message.getByTestId("message-bubble");
const rows = async (api, id) => (await api.get(`/conversations/${id}`)).messages;

async function storedRows(api, id, count) {
  return pollUntil(
    async () => {
      const all = await rows(api, id);
      return all.length === count ? all : null;
    },
    { timeoutMs: 20_000, what: `${count} stored rows in conversation ${id}` }
  );
}

test("a model installed through the download path", async ({ api }) => {
  model = await provisionModel(api);
  expect(model.local).toBe(1);
});

test.describe("the child runs out of memory", () => {
  test.use({
    allowedBackendErrors: [
      (record) => childOutOfMemoryError({ threadId: conversations.oom })(record),
    ],
  });

  test("the window shows the app's failure sentence with the cause behind Details", async ({
    appPage,
    api,
  }) => {
    const failing = "Answer this [MOCK:error=oom]";
    conversations.oom = await startConversation(appPage, model.id, failing);
    const answer = answers(appPage).last();
    await expect(answer).toHaveAttribute("data-error", "true", { timeout: 30_000 });
    await expect(answer).toHaveAttribute("data-streaming", "false");
    await expect(bubbleOf(answer)).toContainText(await generationFailed(appPage));
    // Never the engine's own words in the sentence: they are behind Details.
    await expect(bubbleOf(answer)).not.toContainText("out of memory");
    await answer.getByTestId("error-details-toggle").click();
    await expect(answer.getByTestId("error-details-text")).toContainText("out of memory");
    await expect(appPage.getByTestId("composer-send")).toBeVisible();

    const stored = await storedRows(api, conversations.oom, 2);
    expect(stored[0].content).toBe(failing);
    expect(stored[1].content).toContain("[ERROR_MESSAGE_SYSTEM]");
  });
});

test.describe("after the child ran out of memory", () => {
  test("the next message is answered cleanly", async ({ appPage, api, controlDir }) => {
    const retry = "Try again please [MOCK:tokens=3]";
    await sendFromComposer(appPage, retry);
    const answer = answers(appPage).last();
    await expect(answer).toHaveAttribute("data-streaming", "false", { timeout: 30_000 });
    await expect(answer).toHaveAttribute("data-error", "false");
    await expect(bubbleOf(answer)).toHaveText(tokens(3));
    const stored = await storedRows(api, conversations.oom, 4);
    expect(stored.map((r) => r.content).slice(2)).toEqual([retry, tokens(3)]);

    // The retry's request carries the failed exchange, closed, then the new
    // message, which is the one the mock reads.
    const [failed, answered] = turnRequests(readJournal(controlDir)).filter((r) =>
      r.body.messages.some((m) => m.role === "user" && m.content === stored[0].content)
    );
    expect(failed.plan).toBe("oom");
    expect(answered.plan).toBe("text");
    expect(carrierText(answered.body)).toBe(retry);
    const roles = answered.body.messages.filter((m) => m.role !== "system").map((m) => m.role);
    expect(roles).toEqual(["user", "assistant", "user"]);
  });
});

test("a prompt over the window says so, with the engine's own numbers", async ({
  appPage,
  api,
  controlDir,
}) => {
  test.skip(E2E_ENGINE === "mlx", "the mock reproduces llama-server's overflow error only");
  // A first exchange gives the conversation a history: the refusal is then
  // about the conversation, not about the message alone.
  const opening = "Tell me plenty [MOCK:tokens=600]";
  conversations.overflow = await startConversation(appPage, model.id, opening);
  await expect(answers(appPage).last()).toHaveAttribute("data-streaming", "false", {
    timeout: 30_000,
  });
  await storedRows(api, conversations.overflow, 2);

  await sendFromComposer(appPage, "And now this [MOCK:error=overflow]");
  const answer = answers(appPage).last();
  await expect(answer).toHaveAttribute("data-error", "true", { timeout: 30_000 });
  await expect(answer).toHaveAttribute("data-curated-kind", "context_overflow");

  // The engine's refusal (llama-server's `exceed_context_size_error`), as the
  // mock journaled it: the last one is this turn's.
  const refusal = await pollUntil(
    () =>
      readJournal(controlDir).findLast(
        (r) => r.event === "response" && r.plan === "overflow" && r.status === 400
      ) || null,
    { timeoutMs: 15_000, what: "the mock's overflow answer" }
  );
  const [, promptTokens, contextTokens] =
    /request \((\d+) tokens\).*context size \((\d+) tokens\)/.exec(refusal.message);
  const stored = await storedRows(api, conversations.overflow, 4);
  const curated = stored[3].trace.find((e) => e.t === "curated_error");
  expect(curated).toMatchObject({
    kind: "context_overflow",
    params: { prompt_tokens: Number(promptTokens), context_tokens: Number(contextTokens) },
  });
  // The window says it in its own words, with those numbers (formatted for
  // the interface language), and no Details: nothing crashed.
  const sentence = localeText(await windowLanguage(appPage), "chat:curated.context_overflow", {
    prompt_tokens: promptTokens,
    context_tokens: contextTokens,
  });
  expect(plainNumbers(await bubbleOf(answer).textContent())).toContain(sentence);
  await expect(answer.getByTestId("error-details")).toHaveCount(0);
});

test.describe("a hold nobody releases", () => {
  test.use({
    allowedBackendErrors: [(record) => holdTimeoutError({ threadId: conversations.hold })(record)],
  });

  test("ends the turn in error once the mock cuts the connection", async ({
    appPage,
    api,
    controlDir,
  }) => {
    test.setTimeout(HOLD_TIMEOUT_MS + 60_000);
    const held = "Never mind me [MOCK:answer-hold=errors-never][MOCK:tokens=2]";
    conversations.hold = await startConversation(appPage, model.id, held);
    await waitForHold(controlDir, "errors-never");
    const answer = answers(appPage).last();
    await expect(answer).toHaveAttribute("data-streaming", "true");

    // Nothing released: after 90 s the mock resets the connection.
    await expect(answer).toHaveAttribute("data-error", "true", {
      timeout: HOLD_TIMEOUT_MS + 30_000,
    });
    await expect(bubbleOf(answer)).toContainText(await generationFailed(appPage));
    await expect(appPage.getByTestId("composer-send")).toBeVisible();
    const timedOut = readJournal(controlDir).find(
      (r) => r.event === "hold" && r.token === "errors-never" && r.state === "timeout"
    );
    expect(timedOut).toBeTruthy();
    const stored = await storedRows(api, conversations.hold, 2);
    expect(stored[1].content).toContain("[ERROR_MESSAGE_SYSTEM]");
  });
});
