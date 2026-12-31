/**
 * gestures: edit, regenerate and take back anywhere (QA-SCENARIOS.md, "Edit,
 * regenerate and delete anywhere"; the CH-E, CH-R and CH-T scenarios of
 * backend/tests/quality/coverage.json). A message in the middle is edited:
 * the one generic confirmation asks first, everything after it leaves the
 * window, the database and the request the model receives (`echo-history`);
 * the last message is edited without a question. An answer in the middle is
 * regenerated after the same confirmation. "Delete" on a finished exchange
 * puts its message back in the composer with its image and its document, and
 * pressed again unpicks the conversation from the end. After an automatic
 * compaction (the conversation's threshold lowered to 50 %), the separator
 * sits above the message of the turn it fired in; the first Delete runs, the
 * second is no longer offered and the backend refuses it.
 *
 * The model is the vision fixture, so a message can carry an image. The
 * exchange with the image and the document is sent through the API (the
 * window's file pickers are the OS's); everything the spec asserts on
 * happens in the window.
 */
import fs from "node:fs";
import path from "node:path";
import { randomUUID } from "node:crypto";
import {
  carrierText,
  sendFromComposer,
  startConversation,
  turnRequests,
} from "./helpers/conversation";
import { localeText, windowLanguage } from "./helpers/locales";
import { readJournal } from "./helpers/mockControl";
import { pollUntil } from "./helpers/poll";
import { HF_FIXTURES } from "./helpers/hfFixtures";
import { provisionModel } from "./helpers/provision";
import { expect, test } from "./fixtures";

test.describe.configure({ mode: "serial" });

const tokens = (n) => Array.from({ length: n }, (_, i) => `tok${i + 1}`).join(" ");
// A 1x1 PNG: what the main process's image reader accepts as an image.
const PNG_1X1 = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
  "base64"
);

let model = null;

const rows = async (api, id) => (await api.get(`/conversations/${id}`)).messages;
const messageOf = (page, rowId) => page.locator(`[data-testid="message"][data-row-id="${rowId}"]`);
const dialog = (page) => page.getByRole("dialog");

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

/** Sends `text` and waits for its stored answer; answers the rows. */
async function exchange(appPage, api, id, text, count) {
  await sendFromComposer(appPage, text);
  const stored = await storedRows(api, id, count);
  expect(stored.at(-2).content).toBe(text);
  // The window settled on the stored rows.
  await expect(messageOf(appPage, stored.at(-1).id)).toHaveAttribute("data-streaming", "false");
  return stored;
}

/** The window shows exactly the stored rows, in order. */
async function expectWindowRows(appPage, stored) {
  const messages = appPage.getByTestId("message");
  await expect(messages).toHaveCount(stored.length);
  for (const [i, row] of stored.entries()) {
    await expect(messages.nth(i)).toHaveAttribute("data-row-id", String(row.id));
  }
}

/** The generic confirmation is on screen, in the window's language, naming nothing. */
async function expectDropFollowingDialog(appPage) {
  const lang = await windowLanguage(appPage);
  const shown = dialog(appPage);
  await expect(shown).toBeVisible();
  await expect(shown.getByRole("heading")).toHaveText(localeText(lang, "chat:dropFollowing.title"));
  await expect(shown).toContainText(localeText(lang, "chat:dropFollowing.body"));
  await expect(appPage.getByTestId("drop-following-confirm")).toHaveText(
    localeText(lang, "chat:dropFollowing.confirm")
  );
}

test("a model installed through the download path, able to see images", async ({ api }) => {
  model = await provisionModel(api, { fixture: HF_FIXTURES.vision });
  expect(model.supports_vision).toBe(true);
});

test.describe("one conversation edited and regenerated", () => {
  const ALPHA = "Alpha [MOCK:tokens=2]";
  const BRAVO = "Bravo [MOCK:tokens=2]";
  const CHARLIE = "Charlie [MOCK:tokens=2]";
  const BRAVO_EDITED = "Bravo, edited [MOCK:echo-history]";
  const BRAVO_AGAIN = "Bravo, once more [MOCK:tokens=3]";
  let id = null;

  test("editing a message in the middle asks once, and what followed leaves the window, the database and the model (CH-E1)", async ({
    appPage,
    api,
    controlDir,
  }) => {
    id = await startConversation(appPage, model.id, ALPHA);
    await storedRows(api, id, 2);
    await exchange(appPage, api, id, BRAVO, 4);
    const before = await exchange(appPage, api, id, CHARLIE, 6);

    const bravo = messageOf(appPage, before[2].id);
    await bravo.hover();
    await bravo.getByTestId("message-edit").click();
    const input = appPage.getByTestId("message-editor-input");
    // Prefilled from the message's record: the words as typed.
    await expect(input).toHaveValue(BRAVO);
    await input.fill(BRAVO_EDITED);
    await appPage.getByTestId("message-editor-send").click();

    await expectDropFollowingDialog(appPage);
    expect((await rows(api, id)).length).toBe(6);
    await appPage.getByTestId("drop-following-confirm").click();

    const after = await storedRows(api, id, 4);
    expect(after.map((r) => r.content.split("\n")[0].split(" [")[0])).toEqual([
      "Alpha",
      "tok1 tok2",
      "Bravo, edited",
      "[echo-history]",
    ]);
    expect(after[0].id).toBe(before[0].id);
    await expectWindowRows(appPage, after);
    await expect(dialog(appPage)).toHaveCount(0);
    // The model received the conversation without what followed the edited
    // message: the echo is the request itself.
    const echo = after[3].content;
    expect(echo).toContain('user: "Alpha [mock:tokens=2]"');
    expect(echo).toContain('user: "Bravo, edited [mock:echo-history]"');
    expect(echo).not.toContain("Charlie");
    expect(echo).not.toContain('"Bravo [mock:');
    const request = turnRequests(readJournal(controlDir)).findLast(
      (r) => carrierText(r.body) === BRAVO_EDITED
    );
    const users = request.body.messages.filter((m) => m.role === "user");
    expect(users.map((m) => carrierText({ messages: [m] }))).toEqual([ALPHA, BRAVO_EDITED]);
  });

  test("editing the last message asks nothing (CH-E2)", async ({ appPage, api }) => {
    const before = await rows(api, id);
    const last = messageOf(appPage, before[2].id);
    await last.hover();
    await last.getByTestId("message-edit").click();
    const input = appPage.getByTestId("message-editor-input");
    await input.fill(BRAVO_AGAIN);
    await input.press("Enter");

    // The state after the edit, waited for explicitly: the edited message
    // under a new row, answered. A confirmation would have held the edit
    // back, so reaching this state proves none was asked.
    const stored = await pollUntil(
      async () => {
        const all = await rows(api, id);
        return all.length === 4 &&
          all[2].content === BRAVO_AGAIN &&
          all[2].id > before.at(-1).id &&
          all[3].sender === "llm" &&
          all[3].content === tokens(3)
          ? all
          : null;
      },
      { timeoutMs: 30_000, what: "the edited last message and its answer" }
    );
    expect(stored.slice(0, 2).map((r) => r.id)).toEqual(before.slice(0, 2).map((r) => r.id));
    await expectWindowRows(appPage, stored);
    await expect(dialog(appPage)).toHaveCount(0);
  });

  test("regenerating an answer in the middle asks the same confirmation, then answers its message again (CH-R1)", async ({
    appPage,
    api,
    controlDir,
  }) => {
    const before = await rows(api, id);
    const firstAnswer = messageOf(appPage, before[1].id);
    await firstAnswer.hover();
    await firstAnswer.getByTestId("message-regenerate").click();

    await expectDropFollowingDialog(appPage);
    await appPage.getByTestId("drop-following-confirm").click();

    const after = await storedRows(api, id, 2);
    expect(after.map((r) => r.content)).toEqual([ALPHA, tokens(2)]);
    expect(after[0].id).toBeGreaterThan(before.at(-1).id);
    await expectWindowRows(appPage, after);
    // The regenerated request holds the message alone, word for word.
    const request = turnRequests(readJournal(controlDir)).findLast(
      (r) => carrierText(r.body) === ALPHA
    );
    expect(request.body.messages.filter((m) => m.role === "user")).toHaveLength(1);
  });
});

test.describe("Delete on a finished exchange", () => {
  const OPENING = "Opening [MOCK:tokens=2]";
  const WITH_FILES = "Look at these [MOCK:tokens=2]";
  let id = null;

  test("puts the last message back in the composer with its image and its document (CH-T1)", async ({
    appPage,
    api,
    e2e,
  }) => {
    id = await startConversation(appPage, model.id, OPENING);
    await storedRows(api, id, 2);
    const folder = path.join(e2e.dataRoot, "e2e-gestures");
    fs.mkdirSync(folder, { recursive: true });
    const image = path.join(folder, "picked.png");
    const document = path.join(folder, "notes.txt");
    fs.writeFileSync(image, PNG_1X1);
    fs.writeFileSync(document, "Notes for the model.\n");
    await api.post(`/conversations/${id}/query`, {
      question: WITH_FILES,
      images: [`data:image/png;base64,${PNG_1X1.toString("base64")}`],
      image_paths: [image],
      attachments: [document],
      client_turn_id: randomUUID(),
    });
    const before = await storedRows(api, id, 4);
    // The message names the conversation's own copies.
    const { path: workdir } = await api.get(`/conversations/${id}/workdir`);
    const copies = path.join(workdir, "attachments");
    expect(before[2].attachments).toMatchObject({
      question: WITH_FILES,
      image_paths: [path.join(copies, "picked.png")],
      attachments: [path.join(copies, "notes.txt")],
    });
    await appPage.reload();
    await expect(appPage.getByTestId("loading-screen")).toHaveCount(0, { timeout: 60_000 });
    await expectWindowRows(appPage, before);

    const last = messageOf(appPage, before[3].id);
    await last.hover();
    // Offered on the last answer only.
    await expect(appPage.getByTestId("message-take-back-last")).toHaveCount(1);
    await last.getByTestId("message-take-back-last").click();

    await expect(appPage.getByTestId("composer-input")).toHaveValue(WITH_FILES);
    await expect(appPage.getByTestId("composer-image")).toHaveCount(1);
    await expect(appPage.getByTestId("composer-attachment")).toHaveText("notes.txt");
    const after = await storedRows(api, id, 2);
    expect(after.map((r) => r.id)).toEqual([before[0].id, before[1].id]);
    await expectWindowRows(appPage, after);
    // A picked file is the user's own: never deleted.
    expect(fs.existsSync(image) && fs.existsSync(document)).toBe(true);
  });

  test("pressed again, it unpicks the conversation from the end (CH-T2)", async ({
    appPage,
    api,
  }) => {
    const before = await rows(api, id);
    const answer = messageOf(appPage, before[1].id);
    await answer.hover();
    await answer.getByTestId("message-take-back-last").click();

    await pollUntil(async () => ((await rows(api, id)).length === 0 ? true : null), {
      timeoutMs: 30_000,
      what: "the emptied conversation",
    });
    await expect(appPage.getByTestId("message")).toHaveCount(0);
    // The second message comes back above the first one's restore.
    await expect(appPage.getByTestId("composer-input")).toHaveValue(`${OPENING}\n\n${WITH_FILES}`);
    // An emptied conversation takes the default name back.
    expect((await api.get(`/conversations/${id}`)).name).toBe("New Conversation");
  });
});

test.describe("after an automatic compaction", () => {
  // About 600 tokens each: with the threshold at 50 % of the fixture's
  // 4096-token window, the conversation compacts within a few turns.
  const big = (n) => `Message ${n} ${"lorem ipsum ".repeat(200)}[MOCK:tokens=2]`;
  let id = null;
  let compactedAt = null;

  test("the separator sits above the message of the turn the compaction fired in (P1)", async ({
    appPage,
    api,
  }) => {
    id = await startConversation(appPage, model.id, big(1));
    await storedRows(api, id, 2);
    await api.patch(`/conversations/${id}`, { llm_id: model.id, compaction_threshold: 50 });
    let stored = null;
    for (let n = 2; n <= 8 && compactedAt === null; n += 1) {
      stored = await exchange(appPage, api, id, big(n), n * 2);
      const marker = (stored.at(-1).trace || []).find((e) => e.t === "compaction");
      if (marker) compactedAt = { stored, marker };
    }
    expect(compactedAt).not.toBe(null);
    const { marker } = compactedAt;
    const question = stored.at(-2);
    // The compaction kept the message of its own turn: the line sits above it.
    expect(marker.kept_from).toBe(question.client_turn_id);
    expect(question.summarized).toBe(false);
    expect(stored[0].summarized).toBe(true);
    const separator = messageOf(appPage, question.id).getByTestId("compaction-separator");
    await expect(separator).toHaveCount(1);
    await expect(
      messageOf(appPage, stored.at(-1).id).getByTestId("compaction-separator")
    ).toHaveCount(0);
    // Above the line nothing is offered; below it, everything.
    await expect(messageOf(appPage, stored[0].id).getByTestId("message-edit")).toHaveCount(0);
    await expect(messageOf(appPage, stored[1].id).getByTestId("message-regenerate")).toHaveCount(0);
    await expect(messageOf(appPage, question.id).getByTestId("message-edit")).toHaveCount(1);
    await expect(
      messageOf(appPage, stored.at(-1).id).getByTestId("message-take-back-last")
    ).toHaveCount(1);
  });

  test("the first Delete runs, the second is no longer offered and the backend refuses it (CH-T3)", async ({
    appPage,
    api,
  }) => {
    const { stored } = compactedAt;
    const last = messageOf(appPage, stored.at(-1).id);
    await last.hover();
    await last.getByTestId("message-take-back-last").click();

    const after = await storedRows(api, id, stored.length - 2);
    await expectWindowRows(appPage, after);
    // What is left is the summarized part: no Delete, Edit or Regenerate.
    expect(after.every((row) => row.summarized)).toBe(true);
    await expect(appPage.getByTestId("message-take-back-last")).toHaveCount(0);
    await expect(appPage.getByTestId("message-edit")).toHaveCount(0);
    await expect(appPage.getByTestId("message-regenerate")).toHaveCount(0);
    // And the backend refuses it the same way: nothing written.
    const lastUser = after.findLast((row) => row.sender === "user");
    const refusal = await api
      .post(`/conversations/${id}/turns/${lastUser.client_turn_id}/retract`)
      .catch((error) => error);
    expect(refusal.status).toBe(409);
    expect(refusal.body.error.detail.reason).toBe("summarized_zone");
    expect((await rows(api, id)).map((r) => r.id)).toEqual(after.map((r) => r.id));
  });
});
