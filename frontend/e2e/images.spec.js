/**
 * images: the images of a conversation stay in it until a summary absorbs
 * them (QA-SCENARIOS.md, "Editing, taking back, slipped messages and
 * images"; the CH-I scenarios of backend/tests/quality/coverage.json). A
 * vision model is sent every image of the thread, each on the message it came
 * with (`echo-history`); the context gauge counts an image at its model's
 * formula, the vision fixture's Qwen2-VL projector; a compaction's summary
 * reads the images of the part it absorbs, each numbered on the line of its
 * own message, and is asked for one sentence per image (`echo-summary`); a family
 * whose server reads one image per request is sent the last one only.
 * Then what is attached is kept with its conversation and read again: the
 * agent's `doc` and `look` on the copies, the originals gone, and the names a
 * summary leaves (CH-S16, CH-S17).
 *
 * The messages with images are sent through the API (the window's file
 * picker is the OS's), as the window posts them: the data URL and the picked
 * file. On Windows and Linux the app runs llama.cpp and the vision fixture is
 * a GGUF with its Qwen2-VL projector; on macOS it runs the MLX engine and the
 * vision fixture is a Qwen2-VL snapshot, which costs an image the same
 * tokens. The one-image family is an MLX one (mlx-vlm's single-image
 * models), so CH-I4 runs on the MLX engine only: in the macOS end-to-end run
 * at the release tag (`e2e-mac`), never in a job on a pull request.
 */
import fs from "node:fs";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { E2E_ENGINE, HF_FIXTURES } from "./helpers/hfFixtures";
import { png, queryWithImage } from "./helpers/images";
import { readJournal, releaseHold, waitForHold } from "./helpers/mockControl";
import { pollUntil } from "./helpers/poll";
import { provisionModel } from "./helpers/provision";
import { expect, test } from "./fixtures";

test.describe.configure({ mode: "serial" });

// 448 x 448 is sent at 224 x 224 (half each side): 8 x 8 cells of 28 pixels
// on the vision fixture's Qwen2-VL (14-pixel patches merged 2 x 2), the GGUF's
// projector or the MLX snapshot's configuration.
const SIDE = 448;
const FORMULA_TOKENS = 64;
const RED = png(SIDE, SIDE, [200, 30, 30]);
const BLUE = png(SIDE, SIDE, [30, 30, 200]);

let model = null;

const rows = async (api, id) => (await api.get(`/conversations/${id}`)).messages;
const imagesIn = (text) => (text.match(/<image_url>/g) || []).length;
// The request's own user messages: an earlier echo the history carries back
// as an answer holds user lines (and images) of its own, never at a line start.
const userLines = (echo) => echo.split("\n").filter((line) => /^#\d+ user: /.test(line));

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

async function newConversation(api, llm) {
  return (await api.post("/conversations/", { llm_id: llm.id })).id;
}

/** Sends `question` with `image` (or alone) through the API; answers the stored rows. */
async function send(api, e2e, id, question, image, count) {
  const folder = path.join(e2e.dataRoot, "e2e-images");
  const body = image
    ? queryWithImage(folder, `${id}-${count}.png`, image, question)
    : { question, client_turn_id: randomUUID() };
  await api.post(`/conversations/${id}/query`, body);
  return storedRows(api, id, count);
}

test.describe("a model that sees images", () => {
  test("installed through the download path", async ({ api }) => {
    model = await provisionModel(api, { fixture: HF_FIXTURES.vision });
    expect(model.supports_vision).toBe(true);
  });

  test("two messages with an image in two turns: the second request carries both, each on its message (CH-I1)", async ({
    api,
    e2e,
  }) => {
    const id = await newConversation(api, model);
    await send(api, e2e, id, "First photo [MOCK:tokens=2]", RED, 2);
    const stored = await send(api, e2e, id, "Second photo [MOCK:echo-history]", BLUE, 4);

    const echo = stored.at(-1).content;
    expect(echo.startsWith("[echo-history]")).toBe(true);
    const users = userLines(echo);
    expect(users).toHaveLength(2);
    expect(users[0]).toContain('"First photo [mock:tokens=2]" + <image_url>');
    expect(users[1]).toContain('"Second photo [mock:echo-history]" + <image_url>');
    expect(imagesIn(echo)).toBe(2);
    expect(echo).not.toContain("[image]");
  });

  test("the context gauge counts an image at its model's formula (CH-I2)", async ({
    api,
    e2e,
    controlDir,
  }) => {
    // The same question, held while its answer is written, once with the
    // image and once without: the gauge reads the thread the turn committed,
    // and the two differ by the image alone.
    async function heldGauge(token, image) {
      const id = await newConversation(api, model);
      const question = `What is in this picture? [MOCK:answer-hold=${token}]`;
      const body = image
        ? queryWithImage(path.join(e2e.dataRoot, "e2e-images"), `${token}.png`, image, question)
        : { question, client_turn_id: randomUUID() };
      const sending = api.post(`/conversations/${id}/query`, body);
      await waitForHold(controlDir, token);
      const usage = await pollUntil(
        async () => {
          const read = await api.get(`/conversations/${id}/context`);
          return read.categories.messages > 10 ? read : null;
        },
        { timeoutMs: 15_000, what: `the gauge of conversation ${id} with its question` }
      );
      releaseHold(controlDir, token);
      await sending;
      return usage;
    }

    const withImage = await heldGauge("img2a", RED);
    const without = await heldGauge("img2b", null);
    expect(withImage.categories.messages - without.categories.messages).toBe(FORMULA_TOKENS);
    expect(withImage.categories.system_prompt).toBe(without.categories.system_prompt);
    expect(withImage.categories.tools).toBe(without.categories.tools);
  });

  test("a compaction of a part with images: one sentence asked per image, each numbered on its message (CH-I3)", async ({
    api,
    e2e,
    controlDir,
  }) => {
    const id = await newConversation(api, model);
    await send(api, e2e, id, "First photo [MOCK:echo-summary][MOCK:tokens=2]", RED, 2);
    await send(api, e2e, id, "Second photo [MOCK:tokens=2]", BLUE, 4);
    await send(api, e2e, id, "Thanks [MOCK:tokens=2]", null, 6);

    // A title or a checkpoint prune of the last turn may still hold the
    // model for a moment: the compaction is refused (409) and asked again.
    const compacted = await pollUntil(
      () =>
        api.post(`/conversations/${id}/compact`).catch((error) => {
          if (error.status === 409 && error.body?.error?.type === "ENGINE_BUSY") return null;
          throw error;
        }),
      { timeoutMs: 30_000, what: `the compaction of conversation ${id}` }
    );
    expect(compacted.summarized).toBeGreaterThan(0);
    // The summary is the pool the summarizer read: each image is numbered on
    // the line of the message it came with, and follows in that order.
    const summary = compacted.summary;
    expect(summary.startsWith("[echo-summary]\n")).toBe(true);
    expect(summary).toContain(
      "Human: First photo [mock:echo-summary][mock:tokens=2] [image 1]\n" +
        "AI: tok1 tok2\nHuman: Second photo [mock:tokens=2] [image 2]\n<image_url>\n<image_url>"
    );
    expect(imagesIn(summary)).toBe(2);
    // The request it answered asked for one sentence per image.
    const request = readJournal(controlDir).findLast(
      (r) => !r.mock && r.event === "request" && r.plan === "summary"
    );
    const parts = request.body.messages[0].content;
    expect(parts.map((p) => p.type)).toEqual(["text", "image_url", "image_url"]);
    expect(parts[0].text).toContain(
      "The images follow the conversation, in the order of their numbers"
    );
  });
});

test.describe("what is attached to a conversation", () => {
  let id = null;
  const LINES = Array.from({ length: 100 }, (_, i) => `line ${i + 1}`);
  /** The messages of the last request an answer's text was asked with. */
  const lastRequest = (controlDir) =>
    readJournal(controlDir).findLast((r) => !r.mock && r.event === "request" && r.plan === "text")
      .body.messages;

  test("is copied with it, and read again once the originals are gone (CH-S16)", async ({
    api,
    e2e,
    controlDir,
  }) => {
    id = await newConversation(api, model);
    const folder = path.join(e2e.dataRoot, "e2e-attachments");
    const body = queryWithImage(folder, "photo.png", RED, "Keep these [MOCK:tokens=2]");
    const report = path.join(folder, "report.txt");
    fs.writeFileSync(report, LINES.join("\n"));
    await api.post(`/conversations/${id}/query`, { ...body, attachments: [report] });
    const [question] = await storedRows(api, id, 2);
    const { path: workdir } = await api.get(`/conversations/${id}/workdir`);
    const copies = path.join(workdir, "attachments");
    expect(question.attachments).toMatchObject({
      image_paths: [path.join(copies, "photo.png")],
      attachments: [path.join(copies, "report.txt")],
    });
    fs.rmSync(folder, { recursive: true });

    const READ = "doc /erudi/attachments/report.txt 99- [MOCK:tool=bash][MOCK:tokens=2]";
    await send(api, e2e, id, READ, null, 4);
    const LOOK = "look /erudi/attachments/photo.png [MOCK:tool=bash][MOCK:tokens=2]";
    const stored = await send(api, e2e, id, LOOK, null, 6);
    const results = stored.flatMap((m) => (m.trace || []).filter((e) => e.t === "tool_result"));
    expect(results[0].text).toContain("line 99\nline 100\n[lines 99-100 of 100: the end]");
    expect(results[1].text).toContain("photo.png: shown to you");
    expect(JSON.stringify(stored)).not.toContain("base64");
    // The request that follows carries the image, in a user message.
    const [result, shown] = lastRequest(controlDir).slice(-2);
    expect(result.role).toBe("tool");
    expect(shown.role).toBe("user");
    expect(shown.content.map((p) => p.type)).toEqual(["text", "image_url"]);
  });

  test("is named after the summary that absorbed it (CH-S17)", async ({ api, e2e, controlDir }) => {
    await send(api, e2e, id, "Thanks [MOCK:tokens=2]", null, 8);
    await pollUntil(
      () =>
        api.post(`/conversations/${id}/compact`).catch((error) => {
          if (error.status === 409 && error.body?.error?.type === "ENGINE_BUSY") return null;
          throw error;
        }),
      { timeoutMs: 30_000, what: `the compaction of conversation ${id}` }
    );
    await send(api, e2e, id, "And now? [MOCK:tokens=2]", null, 10);
    const summary = lastRequest(controlDir).find((m) => m.role === "user").content;
    expect(summary).toContain("attached to this conversation, kept with it, each with");
    expect(summary).toContain(
      "- look /erudi/attachments/photo.png\n- doc /erudi/attachments/report.txt"
    );
  });
});

test.describe("a family that reads one image per request", () => {
  test.skip(E2E_ENGINE !== "mlx", "mlx-vlm's single-image families: the MLX engine (macOS) only");

  test("only the last image goes, and the turns stay healthy (CH-I4)", async ({ api, e2e }) => {
    const oneImage = await provisionModel(api, { fixture: HF_FIXTURES.oneImage });
    expect(oneImage.supports_vision).toBe(true);
    const id = await newConversation(api, oneImage);
    await send(api, e2e, id, "First photo [MOCK:tokens=2]", RED, 2);
    // The mock refuses a second image as mlx-vlm does: an answer proves one went.
    const second = await send(api, e2e, id, "Second photo [MOCK:echo-history]", BLUE, 4);
    const third = await send(api, e2e, id, "And now? [MOCK:echo-history]", null, 6);

    for (const echo of [second.at(-1).content, third.at(-1).content]) {
      expect(echo.startsWith("[echo-history]")).toBe(true);
      const users = userLines(echo);
      expect(imagesIn(users.join("\n"))).toBe(1);
      expect(users[0]).toContain("First photo [mock:tokens=2] [image]");
      expect(users[1]).toContain('"Second photo [mock:echo-history]" + <image_url>');
    }
  });
});
