/**
 * queue: the Fluid-conversation queue (QA-SCENARIOS.md, "Queue in the same
 * conversation"). An answer is held by the inference mock (`answer-hold`)
 * while messages are sent: each shows as queued below it, and the spec waits
 * until the window has mirrored each one to the backend's queue before it
 * lets the answer go (the mirror POST is asynchronous: helpers/conversation.js
 * `waitForMirror`). Released, the queued messages run one by one in the order
 * they were sent; a queued message clicked leaves the queue for the composer;
 * Stop with messages queued hands them back to the composer, in order, and
 * sends nothing; after a Stop before any word, the next message goes to the
 * model with the stopped question marked as stopped; after a Stop mid-answer,
 * with the answer as it was shown and the stop said at the start of the next
 * message. Each test starts its own conversation.
 */
import {
  carrierText,
  queuedIds,
  sendFromComposer,
  startConversation,
  turnRequests,
  waitForMirror,
} from "./helpers/conversation";
import { readJournal, releaseHold, waitForHold } from "./helpers/mockControl";
import { pollUntil } from "./helpers/poll";
import { provisionModel } from "./helpers/provision";
import { expect, test } from "./fixtures";

test.describe.configure({ mode: "serial" });

const tokens = (n) => Array.from({ length: n }, (_, i) => `tok${i + 1}`).join(" ");

let model = null;

const rows = async (api, id) => (await api.get(`/conversations/${id}`)).messages;
const queuedBubbles = (page) => page.getByTestId("queued-message");

/** The held turn's live answer is on screen, and the hold is the mock's. */
async function holdFirstAnswer(appPage, controlDir, token, text) {
  const id = await startConversation(appPage, model.id, text);
  await waitForHold(controlDir, token);
  const live = appPage.locator('[data-testid="message"][data-sender="assistant"]').last();
  await expect(live).toHaveAttribute("data-streaming", "true");
  return id;
}

/** Sends each of `texts` while the answer is held; answers their mirror names, once mirrored. */
async function queueWhileHeld(appPage, api, id, texts) {
  for (const [i, text] of texts.entries()) {
    await sendFromComposer(appPage, text);
    await expect(queuedBubbles(appPage)).toHaveCount(i + 1);
  }
  const ids = await queuedIds(appPage);
  expect(ids.every((queueId) => /^[0-9a-f-]{36}$/.test(queueId))).toBe(true);
  // Only once every message has its row may the held answer go.
  const mirrored = await waitForMirror(api, id, ids);
  expect(mirrored.map((row) => row.question)).toEqual(texts);
  return ids;
}

test("a model installed through the download path", async ({ api }) => {
  model = await provisionModel(api);
  expect(model.local).toBe(1);
});

test("messages sent while an answer is written wait in the queue and run in order", async ({
  appPage,
  api,
  controlDir,
}) => {
  const first = "First question [MOCK:answer-hold=queue-order][MOCK:tokens=3]";
  const second = "Second question [MOCK:tokens=2]";
  const third = "Third question [MOCK:tokens=4]";
  const id = await holdFirstAnswer(appPage, controlDir, "queue-order", first);

  await queueWhileHeld(appPage, api, id, [second, third]);
  // Queued below the answer being written, in the order sent; the button
  // stays Stop meanwhile.
  await expect(queuedBubbles(appPage).nth(0)).toContainText(second);
  await expect(queuedBubbles(appPage).nth(1)).toContainText(third);
  await expect(appPage.getByTestId("composer-stop")).toBeVisible();
  // Nothing queued has reached the model yet.
  const carriers = () =>
    turnRequests(readJournal(controlDir))
      .map((r) => carrierText(r.body))
      .filter((text) => [first, second, third].includes(text));
  expect(carriers()).toEqual([first]);

  releaseHold(controlDir, "queue-order");
  await expect(queuedBubbles(appPage)).toHaveCount(0, { timeout: 30_000 });
  await expect(appPage.getByTestId("composer-send")).toBeVisible({ timeout: 30_000 });

  const stored = await pollUntil(
    async () => {
      const all = await rows(api, id);
      return all.length === 6 ? all : null;
    },
    { timeoutMs: 30_000, what: "the three exchanges stored" }
  );
  expect(stored.map((r) => [r.sender, r.content])).toEqual([
    ["user", first],
    ["llm", tokens(3)],
    ["user", second],
    ["llm", tokens(2)],
    ["user", third],
    ["llm", tokens(4)],
  ]);
  // One at a time, in the order sent, each seeing the previous answers.
  expect(carriers()).toEqual([first, second, third]);
  const turns = turnRequests(readJournal(controlDir)).filter((r) =>
    [first, second, third].includes(carrierText(r.body))
  );
  const history = turns[2].body.messages.filter((m) => m.role !== "system");
  expect(history.map((m) => [m.role, m.content])).toEqual([
    ["user", first],
    ["assistant", tokens(3)],
    ["user", second],
    ["assistant", tokens(2)],
    ["user", third],
  ]);
  expect(await api.get(`/conversations/${id}/queue`)).toEqual([]);
  await expect(appPage.locator('[data-testid="message"][data-row-id]')).toHaveCount(6);
});

test("a queued message clicked leaves the queue for the composer, and is never sent", async ({
  appPage,
  api,
  controlDir,
}) => {
  const first = "Hold on to this [MOCK:answer-hold=queue-pull][MOCK:tokens=2]";
  const pulled = "Pull me back [MOCK:tokens=5]";
  const kept = "Keep me [MOCK:tokens=1]";
  const id = await holdFirstAnswer(appPage, controlDir, "queue-pull", first);
  const [pulledId, keptId] = await queueWhileHeld(appPage, api, id, [pulled, kept]);

  await queuedBubbles(appPage).nth(0).getByRole("button").click();
  await expect(queuedBubbles(appPage)).toHaveCount(1);
  await expect(queuedBubbles(appPage).first()).toHaveAttribute("data-queue-id", keptId);
  await expect(appPage.getByTestId("composer-input")).toHaveValue(pulled);
  // Its row goes with it; the other one stays.
  await pollUntil(
    async () => {
      const ids = (await api.get(`/conversations/${id}/queue`)).map((row) => row.queue_id);
      return ids.length === 1 && ids[0] === keptId ? true : null;
    },
    { timeoutMs: 15_000, what: `the queue row ${pulledId} deleted` }
  );

  releaseHold(controlDir, "queue-pull");
  await expect(queuedBubbles(appPage)).toHaveCount(0, { timeout: 30_000 });
  await expect(appPage.getByTestId("composer-stop")).toHaveCount(0, { timeout: 30_000 });
  const stored = await pollUntil(
    async () => {
      const all = await rows(api, id);
      return all.length === 4 ? all : null;
    },
    { timeoutMs: 30_000, what: "the two exchanges stored" }
  );
  expect(stored.map((r) => r.content)).toEqual([first, tokens(2), kept, tokens(1)]);
  const carriers = turnRequests(readJournal(controlDir)).map((r) => carrierText(r.body));
  expect(carriers).not.toContain(pulled);
  // The pulled-back text is still in the composer, unsent.
  await expect(appPage.getByTestId("composer-input")).toHaveValue(pulled);
  await appPage.getByTestId("composer-input").fill("");
});

test("Stop with messages queued hands them back to the composer, in order, and sends nothing", async ({
  appPage,
  api,
  controlDir,
}) => {
  const first = "Wait for me [MOCK:answer-hold=queue-stop][MOCK:tokens=2]";
  const second = "Second in line [MOCK:tokens=1]";
  const third = "Third in line [MOCK:tokens=1]";
  const id = await holdFirstAnswer(appPage, controlDir, "queue-stop", first);
  await queueWhileHeld(appPage, api, id, [second, third]);

  await appPage.getByTestId("composer-stop").click();
  await expect(appPage.getByTestId("composer-send")).toBeVisible();
  await expect(queuedBubbles(appPage)).toHaveCount(0);
  // The queued messages come back in order, the first above the second, once
  // the backend has answered their DELETEs (it decides what comes back).
  const input = appPage.getByTestId("composer-input");
  await expect
    .poll(async () => {
      const value = await input.inputValue();
      return value.includes(second) && value.includes(third);
    })
    .toBe(true);
  const restored = await input.inputValue();
  expect(restored).toContain(second);
  expect(restored).toContain(third);
  expect(restored.indexOf(second)).toBeLessThan(restored.indexOf(third));

  // The held answer stopped: the mock saw its client leave the hold.
  await pollUntil(
    () =>
      readJournal(controlDir).find(
        (r) => r.event === "hold" && r.token === "queue-stop" && r.state === "closed"
      ) || null,
    { timeoutMs: 15_000, what: "the hold on queue-stop closed by the client" }
  );
  // Nothing was sent: the answer before any word is the interrupted one, and
  // the queue's rows are gone.
  const stored = await pollUntil(
    async () => {
      const all = await rows(api, id);
      return all.length === 2 ? all : null;
    },
    { timeoutMs: 15_000, what: "the stopped exchange stored" }
  );
  expect(stored[0].content).toBe(first);
  const answer = appPage.locator('[data-testid="message"][data-sender="assistant"]').last();
  await expect(answer).toHaveAttribute("data-row-id", String(stored[1].id));
  await expect(answer).toHaveAttribute("data-interrupted", "true");
  await pollUntil(
    async () => ((await api.get(`/conversations/${id}/queue`)).length === 0 ? true : null),
    { timeoutMs: 15_000, what: "the queue rows deleted" }
  );
  const carriers = turnRequests(readJournal(controlDir)).map((r) => carrierText(r.body));
  expect(carriers).not.toContain(second);
  expect(carriers).not.toContain(third);
  await appPage.getByTestId("composer-input").fill("");
});

// What closes a turn stopped before any word (`INTERRUPTED_ANSWER_MESSAGE`)
// and what the model reads after its question (`STOPPED_QUESTION_NOTE`), in
// backend/src/agents/runner.py.
const INTERRUPTED_ANSWER = "[The answer was interrupted.]";
const STOPPED_QUESTION_NOTE = "[The user stopped this message before any answer.]";

test("after a Stop before any word, the next message reaches the model with the stopped question marked as stopped", async ({
  appPage,
  api,
  controlDir,
}) => {
  const stopped = "Explain how glaciers form [MOCK:answer-hold=stop-before-word]";
  const next = "Reply only: END [MOCK:tokens=1]";
  const id = await holdFirstAnswer(appPage, controlDir, "stop-before-word", stopped);

  await appPage.getByTestId("composer-stop").click();
  await expect(appPage.getByTestId("composer-send")).toBeVisible();
  await pollUntil(
    () =>
      readJournal(controlDir).find(
        (r) => r.event === "hold" && r.token === "stop-before-word" && r.state === "closed"
      ) || null,
    { timeoutMs: 15_000, what: "the hold on stop-before-word closed by the client" }
  );
  await pollUntil(async () => ((await rows(api, id)).length === 2 ? true : null), {
    timeoutMs: 15_000,
    what: "the stopped exchange stored",
  });

  await sendFromComposer(appPage, next);
  const request = await pollUntil(
    () => turnRequests(readJournal(controlDir)).find((r) => carrierText(r.body) === next) || null,
    { timeoutMs: 20_000, what: "the request of the next message" }
  );
  const conversation = request.body.messages
    .filter((m) => m.role === "user" || m.role === "assistant")
    .map((m) => [m.role, m.content]);
  expect(conversation).toEqual([
    ["user", `${stopped}\n\n${STOPPED_QUESTION_NOTE}`],
    ["assistant", INTERRUPTED_ANSWER],
    ["user", next],
  ]);
  // The note is in the request only: the stored question is as it was typed.
  const stored = await pollUntil(
    async () => {
      const all = await rows(api, id);
      return all.length === 4 ? all : null;
    },
    { timeoutMs: 20_000, what: "the next exchange stored" }
  );
  expect(stored[0].content).toBe(stopped);
  expect(stored[3].content).toBe(tokens(1));
});

// What the model reads at the start of the message after an answer stopped
// mid-way (`CUT_ANSWER_USER_NOTE` in backend/src/agents/runner.py).
const CUT_ANSWER_USER_NOTE = "[The user stopped the previous answer before it finished.]";

test("after a Stop mid-answer, the next message reaches the model after that answer as it was shown, with the stop said before its words", async ({
  appPage,
  api,
  controlDir,
}) => {
  const stopped = "Write two hundred words about rivers [MOCK:tokens=300][MOCK:delay=100ms]";
  const next = "Reply only: END [MOCK:tokens=1]";
  const id = await startConversation(appPage, model.id, stopped);
  const answer = appPage.locator('[data-testid="message"][data-sender="assistant"]').last();
  await expect(answer.getByTestId("message-bubble")).toContainText("tok3", { timeout: 30_000 });

  await appPage.getByTestId("composer-stop").click();
  await expect(appPage.getByTestId("composer-send")).toBeVisible();
  const stored = await pollUntil(
    async () => {
      const all = await rows(api, id);
      return all.length === 2 ? all : null;
    },
    { timeoutMs: 15_000, what: "the stopped exchange stored" }
  );
  // The stored row and the screen hold the words written, only a prefix of
  // the answer, and nothing after them.
  const partial = stored[1].content;
  expect(partial).toMatch(/^tok1( tok\d+)*$/);
  expect(partial.split(" ").length).toBeLessThan(300);
  await expect(answer).toHaveAttribute("data-row-id", String(stored[1].id));
  await expect(answer.getByTestId("message-bubble")).toHaveText(partial);
  await expect(answer).toHaveAttribute("data-interrupted", "false");

  await sendFromComposer(appPage, next);
  const noted = `${CUT_ANSWER_USER_NOTE}\n\n${next}`;
  const request = await pollUntil(
    () => turnRequests(readJournal(controlDir)).find((r) => carrierText(r.body) === noted) || null,
    { timeoutMs: 20_000, what: "the request of the next message" }
  );
  const conversation = request.body.messages
    .filter((m) => m.role === "user" || m.role === "assistant")
    .map((m) => [m.role, m.content]);
  // The answer exactly as it was shown; the stop said on the user's side, in
  // the next message. The question was answered with words: it carries no
  // stopped-question note.
  expect(conversation).toEqual([
    ["user", stopped],
    ["assistant", partial],
    ["user", noted],
  ]);
  // The note is in the request only: the stored rows are unchanged.
  const after = await pollUntil(
    async () => {
      const all = await rows(api, id);
      return all.length === 4 ? all : null;
    },
    { timeoutMs: 20_000, what: "the next exchange stored" }
  );
  expect(after[1].content).toBe(partial);
  expect(after[2].content).toBe(next);
  expect(after[3].content).toBe(tokens(1));
});
