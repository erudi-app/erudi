/**
 * Conversations driven through the window, and what the specs read back of
 * them: the queue's mirror in the backend, the requests the inference mock
 * received (its journal), the numbers a sentence shows.
 *
 * The window is read through `data-testid` attributes only
 * (frontend/e2e/README.md, "Reading a conversation"): `message` (with
 * `data-sender`, `data-row-id`, `data-streaming`, `data-error`,
 * `data-interrupted`, `data-curated-kind`), `message-bubble`,
 * `queued-message` (`data-queue-id`), `composer-input`, `composer-send`,
 * `composer-stop`, `trace-strip`.
 */
import { pollUntil } from "./poll";

const CHAT_PATH = "/v1/chat/completions";
// The requests the mock recognises by their shape and never reads for
// directives (tools/inference-mock/README.md, "The reading rule").
const NOT_TURNS = new Set(["ping", "title", "summary"]);
const CONVERSATION_URL = /#\/erudi\/conversations\/(\d+)(?:[?/]|$)/;

/**
 * The mirror wait: the window writes each queued message to the backend's
 * queue (`POST /conversations/{id}/queue`) after it shows the message as
 * queued, asynchronously. A spec that lets an answer go before that write
 * would race it: the message could be sent before its row exists. Polls
 * `GET /conversations/{id}/queue` until every one of `queueIds` (the
 * bubbles' `data-queue-id`) has its row, and answers the rows.
 * @param {{get: (path: string) => Promise<object[]>}} api
 * @param {number | string} conversationId
 * @param {string[]} queueIds
 * @param {{timeoutMs?: number, intervalMs?: number}} [options]
 * @returns {Promise<object[]>}
 */
export async function waitForMirror(
  api,
  conversationId,
  queueIds,
  { timeoutMs = 15000, intervalMs = 100 } = {}
) {
  if (!queueIds.length || queueIds.some((id) => typeof id !== "string" || !id)) {
    throw new Error(`waitForMirror needs the queue id of each queued message: ${queueIds}`);
  }
  let missing = queueIds;
  try {
    return await pollUntil(
      async () => {
        const rows = await api.get(`/conversations/${conversationId}/queue`);
        const present = new Set(rows.map((row) => row.queue_id));
        missing = queueIds.filter((id) => !present.has(id));
        return missing.length ? null : rows;
      },
      { timeoutMs, intervalMs, what: "the queue's mirror" }
    );
  } catch (error) {
    throw new Error(
      `conversation ${conversationId}: no queue row for ${missing.join(", ")} (${error.message})`
    );
  }
}

/**
 * How the note the backend adds after a slipped message opens: it quotes the
 * turn's messages, so what follows is never read for directives. Held to the
 * backend's by backend/tests/test_inference_mock.py.
 */
export const PENDING_NOTE_OPENING = "[You have not answered my earlier messages yet.";

/** The conversation id in a window URL (`#/erudi/conversations/<id>`), else null. */
export function conversationIdFromUrl(url) {
  const match = CONVERSATION_URL.exec(String(url));
  return match ? Number(match[1]) : null;
}

const textOf = (content) =>
  typeof content === "string"
    ? content
    : Array.isArray(content)
      ? content
          .filter((part) => part && part.type === "text")
          .map((part) => part.text)
          .join("")
      : "";

/**
 * The text of the message a chat request is about: the last `user` message
 * that carries a `[MOCK:` directive (the mock's reading rule), or null.
 * @param {{messages?: object[]}} body
 */
export function carrierText(body) {
  const messages = Array.isArray(body?.messages) ? body.messages : [];
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const [head, ...note] = textOf(messages[i].content).split(PENDING_NOTE_OPENING);
    const text = note.length ? head.trimEnd() : head;
    if (messages[i].role === "user" && text.includes("[MOCK:")) return text;
  }
  return null;
}

/**
 * The chat mock's requests that are turns (not a readiness ping, a title or a
 * summary), in the order they came: `{body, plan, hold}` each.
 * @param {object[]} journal - `readJournal(controlDir)`.
 */
export function turnRequests(journal) {
  return journal.filter(
    (r) => !r.mock && r.event === "request" && r.path === CHAT_PATH && !NOT_TURNS.has(r.plan)
  );
}

/**
 * `text` with the digit-group separators of the interface's languages
 * removed (`4,097`, `4.097`, `4 097` all read `4097`), so a spec compares a
 * number the window formatted with the one the backend stored.
 */
export function plainNumbers(text) {
  return String(text).replace(/(\d)[,.\u00a0\u202f ](?=\d{3}(?!\d))/g, "$1");
}

// ── The window ───────────────────────────────────────────────────────────────

/**
 * The home page (a new conversation) with `modelId` selected (`?model=`),
 * once its composer takes text. The app opens on the home page: a model the
 * spec installed since is read again for the reference, which also closes the
 * first-launch welcome dialog (it shows only while no model is installed).
 */
export async function openNewChat(page, modelId, { timeoutMs = 60000 } = {}) {
  await page.getByTestId("loading-screen").waitFor({ state: "detached", timeout: timeoutMs });
  await page.evaluate((id) => {
    window.location.hash = `#/erudi/chat?model=${id}`;
  }, modelId);
  const box = page.getByTestId("composer-input");
  await pollUntil(async () => ((await box.isEnabled()) ? true : null), {
    timeoutMs,
    what: "the new conversation's composer",
  });
}

/** Types `text` in the composer and presses Enter; answers once it is sent (the box emptied). */
export async function sendFromComposer(page, text, { timeoutMs = 15000 } = {}) {
  const box = page.getByTestId("composer-input");
  await box.fill(text);
  await box.press("Enter");
  await pollUntil(async () => ((await box.inputValue()) === "" ? true : null), {
    timeoutMs,
    what: `the composer to send ${JSON.stringify(text)}`,
  });
}

/**
 * Starts a conversation with `modelId` from the new-conversation page and
 * answers its id, once the window shows it.
 */
export async function startConversation(page, modelId, text, { timeoutMs = 30000 } = {}) {
  await openNewChat(page, modelId);
  await sendFromComposer(page, text);
  return pollUntil(() => conversationIdFromUrl(page.url()), {
    timeoutMs,
    what: "the new conversation's page",
  });
}

/** The `data-queue-id` of every queued bubble, top to bottom. */
export async function queuedIds(page) {
  const bubbles = page.getByTestId("queued-message");
  const ids = [];
  for (let i = 0; i < (await bubbles.count()); i += 1) {
    ids.push(await bubbles.nth(i).getAttribute("data-queue-id"));
  }
  return ids;
}
