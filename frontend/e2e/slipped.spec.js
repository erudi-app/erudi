/**
 * slipped: messages sent while an answer is written slip into it at its next
 * tool step (QA-SCENARIOS.md, "Editing, taking back, slipped messages and
 * images"; the CH-M scenarios of backend/tests/quality/coverage.json). The
 * inference mock holds the turn's tool step (`tool-hold`) while messages are
 * sent; once each is mirrored to the backend's queue the step goes on, and
 * the backend takes them into the answer before its next model call: each
 * one a message of its own, between the question and the answer, and the
 * model reads them after the tool's result (`echo-history`). A turn with no
 * tool step keeps them queued; a message larger than the whole context
 * window never slips in and gets the standard refusal as its own turn; Stop
 * after a slip keeps the slipped message once and gives the waiting ones
 * back; taking the live turn back gives back the question and what slipped
 * into it.
 *
 * A tool step needs a turn that carries tools: a plain conversation carries
 * none (backend `kb_mode.plan_turn`, #129), so the turns that hold a tool
 * step run on Knowledge Base assistants of the installed models
 * (`provisionKnowledgeBaseAssistant`: the calculator and the knowledge-base
 * search; the mock's `tool-hold` calls the calculator). The turn with no tool
 * step runs on the plain model.
 *
 * By the mock's convention (tools/inference-mock/README.md, "The reading
 * rule") a message that slips in carries no directive: the turn's question
 * stays the message the mock reads. Every other message carries one.
 */
import fs from "node:fs";
import path from "node:path";
import {
  PENDING_NOTE_OPENING,
  carrierText,
  queuedIds,
  sendFromComposer,
  startConversation,
  turnRequests,
  waitForMirror,
} from "./helpers/conversation";
import { HF_FIXTURES } from "./helpers/hfFixtures";
import { readJournal, releaseHold, waitForHold } from "./helpers/mockControl";
import { pollUntil } from "./helpers/poll";
import { provisionKnowledgeBaseAssistant, provisionModel } from "./helpers/provision";
import { expect, test } from "./fixtures";

test.describe.configure({ mode: "serial" });

const tokens = (n) => Array.from({ length: n }, (_, i) => `tok${i + 1}`).join(" ");

let model = null;
// Knowledge Base assistants of the reference and the strict model: their
// turns carry tools.
let tools = null;
let strictTools = null;

const rows = async (api, id) => (await api.get(`/conversations/${id}`)).messages;
const queuedBubbles = (page) => page.getByTestId("queued-message");
const messageOf = (page, rowId) => page.locator(`[data-testid="message"][data-row-id="${rowId}"]`);
const liveAnswer = (page) =>
  page.locator('[data-testid="message"][data-sender="assistant"]').last();

/** The stored rows once there are `count` of them and the last is an answer. */
async function storedRows(api, id, count) {
  return pollUntil(
    async () => {
      const all = await rows(api, id);
      return all.length === count && all.at(-1).sender === "llm" ? all : null;
    },
    { timeoutMs: 30_000, what: `${count} stored rows in conversation ${id}` }
  );
}

/** Sends each of `texts` while the turn is held; answers their queue ids once mirrored. */
async function sendWhileHeld(appPage, api, id, texts) {
  const before = (await queuedIds(appPage)).length;
  for (const [i, text] of texts.entries()) {
    await sendFromComposer(appPage, text);
    await expect(queuedBubbles(appPage)).toHaveCount(before + i + 1);
  }
  const ids = (await queuedIds(appPage)).slice(before);
  // Only once every message has its row may the held step go: the backend
  // takes them from its queue.
  await waitForMirror(api, id, ids);
  return ids;
}

/** The echoed request's lines after the system prompt, role and text only. */
function echoedTurn(answer) {
  return answer
    .split("\n")
    .filter((line) => /^#\d+ /.test(line) && !/^#\d+ system:/.test(line))
    .map((line) => line.replace(/^#\d+ /, ""));
}

test("two models installed through the download path, one with a strict template, each with an assistant that carries tools", async ({
  api,
  e2e,
}) => {
  model = await provisionModel(api);
  const strict = await provisionModel(api, { fixture: HF_FIXTURES.mistral });
  const folder = path.join(e2e.dataRoot, "e2e-slipped");
  fs.mkdirSync(folder, { recursive: true });
  const notes = path.join(folder, "notes.txt");
  fs.writeFileSync(notes, "The meeting is on Tuesday at ten, in the blue room.\n");
  tools = await provisionKnowledgeBaseAssistant(api, model, {
    name: "Slipped Notes",
    paths: [notes],
  });
  strictTools = await provisionKnowledgeBaseAssistant(api, strict, {
    name: "Slipped Notes Strict",
    paths: [notes],
  });
  expect(tools.is_attached_to_kb).toBeTruthy();
  expect(strictTools.is_attached_to_kb).toBeTruthy();
});

test("a message sent during a tool step slips in after the tool's result (CH-M1)", async ({
  appPage,
  api,
  controlDir,
}) => {
  const question = "Compute it [MOCK:tool-hold=slip-one][MOCK:echo-history]";
  const slipped = "And say hello";
  const id = await startConversation(appPage, tools.id, question);
  await waitForHold(controlDir, "slip-one");
  const [queueId] = await sendWhileHeld(appPage, api, id, [slipped]);

  releaseHold(controlDir, "slip-one");

  const stored = await storedRows(api, id, 3);
  expect(stored.map((r) => [r.sender, r.content.split("\n")[0]])).toEqual([
    ["user", question],
    ["user", slipped],
    ["llm", "[echo-history]"],
  ]);
  expect(stored[1].client_turn_id).toBe(queueId);
  // The model read it after the tool's result, as a message of its own.
  const turn = echoedTurn(stored[2].content);
  expect(turn[0]).toMatch(/^user: "Compute it/);
  // An answer that calls a tool carries no text: the client sends null.
  expect(turn[1]).toMatch(/^assistant: null tool_call=calculator/);
  expect(turn[2]).toMatch(/^tool id=/);
  // The note after it names the question still to answer.
  expect(turn[3].startsWith(`user: "${slipped}\\n\\n${PENDING_NOTE_OPENING}`)).toBe(true);
  expect(turn[3]).toContain("1. Compute it");
  expect(turn[3]).toContain(`2. ${slipped}`);
  // The window shows it between the question and the answer, out of the queue.
  await expect(queuedBubbles(appPage)).toHaveCount(0);
  const messages = appPage.getByTestId("message");
  await expect(messages).toHaveCount(3);
  await expect(messages.nth(1)).toHaveAttribute("data-row-id", String(stored[1].id));
  await expect(messages.nth(1)).toHaveAttribute("data-sender", "user");
  expect(await api.get(`/conversations/${id}/queue`)).toEqual([]);
});

test("two messages are two messages for the model, on a strict template too (CH-M2)", async ({
  appPage,
  api,
  controlDir,
}) => {
  const question = "Compute twice [MOCK:tool-hold=slip-two][MOCK:echo-history]";
  const first = "First slipped";
  const second = "Second slipped";
  const id = await startConversation(appPage, strictTools.id, question);
  await waitForHold(controlDir, "slip-two");
  await sendWhileHeld(appPage, api, id, [first, second]);

  releaseHold(controlDir, "slip-two");

  const stored = await storedRows(api, id, 4);
  expect(stored.map((r) => r.content.split("\n")[0])).toEqual([
    question,
    first,
    second,
    "[echo-history]",
  ]);
  // The strict template needs an empty answer before each: in the request
  // only, never stored.
  const turn = echoedTurn(stored[3].content);
  expect(turn.slice(2)).toEqual([
    expect.stringMatching(/^tool id=/),
    'assistant: ""',
    `user: "${first}"`,
    'assistant: ""',
    expect.stringContaining(`user: "${second}\\n\\n${PENDING_NOTE_OPENING}`),
  ]);
  // One note, after the last message, naming the three in order.
  expect(turn.at(-1)).toMatch(/1\. Compute twice.*2\. First slipped.*3\. Second slipped/);
  await expect(appPage.getByTestId("message")).toHaveCount(4);
  await expect(appPage.locator('[data-testid="message"][data-error="true"]')).toHaveCount(0);
});

test("Stop after a slip keeps it once and gives the waiting messages back, with no notice (CH-M3)", async ({
  appPage,
  api,
  controlDir,
}) => {
  const question =
    "Hold both [MOCK:tool-hold=stop-tool][MOCK:answer-hold=stop-answer][MOCK:tokens=3]";
  const slipped = "I slip in";
  const waiting = ["I wait one", "I wait two"];
  const id = await startConversation(appPage, tools.id, question);
  await waitForHold(controlDir, "stop-tool");
  const [slippedId] = await sendWhileHeld(appPage, api, id, [slipped]);
  releaseHold(controlDir, "stop-tool");
  // The answer's step is held: the slipped message is a row already.
  await waitForHold(controlDir, "stop-answer");
  await pollUntil(
    async () => ((await rows(api, id)).some((r) => r.client_turn_id === slippedId) ? true : null),
    { timeoutMs: 15_000, what: "the slipped message stored" }
  );
  await sendWhileHeld(appPage, api, id, waiting);

  await appPage.getByTestId("composer-stop").click();

  const input = appPage.getByTestId("composer-input");
  await expect
    .poll(async () => {
      const value = await input.inputValue();
      return waiting.every((text) => value.includes(text));
    })
    .toBe(true);
  const restored = await input.inputValue();
  expect(restored.indexOf(waiting[0])).toBeLessThan(restored.indexOf(waiting[1]));
  expect(restored).not.toContain(slipped);
  const stored = await storedRows(api, id, 3);
  expect(stored.map((r) => r.content)).toEqual([question, slipped, stored[2].content]);
  expect(stored.filter((r) => r.content === slipped)).toHaveLength(1);
  await expect(messageOf(appPage, stored[2].id)).toHaveAttribute("data-interrupted", "true");
  // Nothing is said about it: no "already sent" line, no notice under a bubble.
  await expect(appPage.locator('[data-testid="queue-notice"][data-kind="gone"]')).toHaveCount(0);
  await expect(appPage.getByTestId("message-notice")).toHaveCount(0);
  expect(await api.get(`/conversations/${id}/queue`)).toEqual([]);
  await input.fill("");
});

test("a message larger than the whole window never slips in and gets the standard refusal (CH-M4)", async ({
  appPage,
  api,
  controlDir,
}) => {
  const question = "Compute this [MOCK:tool-hold=too-big][MOCK:tokens=2]";
  // Far past the fixture's 4096-token window on its own.
  const huge = `${"lorem ipsum dolor sit amet ".repeat(1200)}[MOCK:tokens=1]`;
  const id = await startConversation(appPage, tools.id, question);
  await waitForHold(controlDir, "too-big");
  await sendWhileHeld(appPage, api, id, [huge]);

  releaseHold(controlDir, "too-big");

  // The answer ends without it; then it runs as its own turn, refused.
  const stored = await storedRows(api, id, 4);
  expect(stored.map((r) => r.sender)).toEqual(["user", "llm", "user", "llm"]);
  expect(stored[1].content).toBe(tokens(2));
  expect(stored[2].content).toBe(huge);
  await expect(messageOf(appPage, stored[3].id)).toHaveAttribute(
    "data-curated-kind",
    "message_too_long"
  );
  // The model never read it: no request held it.
  const carriers = turnRequests(readJournal(controlDir)).map((r) => carrierText(r.body));
  expect(carriers).not.toContain(huge);
});

test("a turn with no tool step keeps the messages queued, then runs them (CH-M5)", async ({
  appPage,
  api,
  controlDir,
}) => {
  const question = "Just answer [MOCK:answer-hold=no-tool][MOCK:tokens=2]";
  const next = "Then me [MOCK:tokens=1]";
  const id = await startConversation(appPage, model.id, question);
  await waitForHold(controlDir, "no-tool");
  await expect(liveAnswer(appPage)).toHaveAttribute("data-streaming", "true");
  await sendWhileHeld(appPage, api, id, [next]);

  releaseHold(controlDir, "no-tool");

  const stored = await storedRows(api, id, 4);
  expect(stored.map((r) => r.content)).toEqual([question, tokens(2), next, tokens(1)]);
});

test("taking the live turn back gives back its question and what slipped into it (CH-M6)", async ({
  appPage,
  api,
  controlDir,
}) => {
  const question =
    "Take me back [MOCK:tool-hold=back-tool][MOCK:answer-hold=back-answer][MOCK:tokens=2]";
  const slipped = "I slipped in before the take-back";
  const id = await startConversation(appPage, tools.id, question);
  await waitForHold(controlDir, "back-tool");
  const [slippedId] = await sendWhileHeld(appPage, api, id, [slipped]);
  releaseHold(controlDir, "back-tool");
  await waitForHold(controlDir, "back-answer");
  await pollUntil(
    async () => ((await rows(api, id)).some((r) => r.client_turn_id === slippedId) ? true : null),
    { timeoutMs: 15_000, what: "the slipped message stored" }
  );

  const live = appPage.locator('[data-testid="message"][data-sender="user"]').first();
  await live.hover();
  await live.getByTestId("message-take-back").click();

  const input = appPage.getByTestId("composer-input");
  await expect
    .poll(async () => {
      const value = await input.inputValue();
      return value.includes(question) && value.includes(slipped);
    })
    .toBe(true);
  const restored = await input.inputValue();
  expect(restored.indexOf(question)).toBeLessThan(restored.indexOf(slipped));
  // Both stores lost the turn and what slipped into it.
  await pollUntil(async () => ((await rows(api, id)).length === 0 ? true : null), {
    timeoutMs: 15_000,
    what: "the conversation emptied",
  });
  await expect(appPage.getByTestId("message")).toHaveCount(0);
  await input.fill("");
});
