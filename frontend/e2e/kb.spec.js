/**
 * kb: a knowledge-base assistant made from a model installed through the
 * app's download path, as a user makes it: the Knowledge Base page, the
 * model, a name, a document picked through the file input, Create and the
 * confirmation. The document is ingested for real (reader, chunking, the
 * embedding double in the embedding child's place, the vector store). The
 * model's chat template gives it verified tool calls, so its turns are agentic
 * on their own (no `ERUDI_KB_AGENTIC`): the model calls `search_knowledge_base`
 * (`[MOCK:tool=search_knowledge_base]`), the excerpt comes back as the tool's
 * result, shows in the reasoning strip and reaches the model's next request,
 * whose answer (`[MOCK:echo-history]`) quotes it. The calculator, offered on
 * agentic turns only, answers a tool round the same way. A second assistant is
 * made on a cloud provider's model (a double the spec starts): its document is
 * searched here, the excerpt alone reaches the provider, and without the
 * provider it waits to be bound to another model (QA-SCENARIOS.md, CH-V7). The Settings then show
 * the embedding model: deleted and downloaded again where it was downloaded
 * (macOS), part of the app elsewhere.
 */
import fs from "node:fs";
import path from "node:path";
import { BackendLog } from "./helpers/backendLog";
import {
  carrierText,
  sendFromComposer,
  startConversation,
  turnRequests,
} from "./helpers/conversation";
import { localeText, windowLanguage } from "./helpers/locales";
import { readJournal } from "./helpers/mockControl";
import { pollUntil } from "./helpers/poll";
import { PROVIDER_KEY, startProviderMock } from "./helpers/providerMock";
import { provisionModel } from "./helpers/provision";
import { expect, test } from "./fixtures";

test.describe.configure({ mode: "serial" });

const ASSISTANT = "Harbour Assistant";
// The document's one fact, which only the knowledge base knows.
const FACT = "The tide at Port Erudi peaks at seventeen minutes past noon";
const DOCUMENT = `Harbour office notes.\n\n${FACT}, as the harbour office recorded it.\n`;
const ASK_DOCUMENTS =
  "When does the tide peak at Port Erudi? [MOCK:tool=search_knowledge_base][MOCK:echo-history]";
const ASK_CALCULATOR = "What is six times seven? [MOCK:tool=calculator][MOCK:echo-history]";

// How long the assistant's job may take, from the confirmation to its result.
const INGESTION_MS = 60_000;

let model = null;
let assistant = null;
let conversationId = null;

const answers = (page) => page.locator('[data-testid="message"][data-sender="assistant"]');
const bubbleOf = (message) => message.getByTestId("message-bubble");
const toolNames = (body) => (body.tools || []).map((t) => t.function?.name).sort();

/**
 * Makes an assistant on the Knowledge Base page, as a user does: the model, a
 * name, a document, Create, the confirmation. Answers its row once ingested.
 */
async function makeAssistant(page, api, { modelId, name, document }) {
  const row = page.locator(`[data-testid="kb-model"][data-model-id="${modelId}"]`);
  await row.click();
  await expect(row).toHaveAttribute("data-selected", "true");
  await page.getByTestId("kb-assistant-name").fill(name);
  await page.getByTestId("kb-file-input").setInputFiles(document);
  // The file is listed by its absolute path (resolved by Electron), nothing refused.
  const listed = page.getByTestId("kb-file");
  await expect(listed).toHaveCount(1);
  expect(path.basename(await listed.getAttribute("data-path"))).toBe(path.basename(document));
  await expect(page.getByTestId("kb-file-notice")).toHaveCount(0);

  await page.getByTestId("kb-create").click();
  // The success message stays 3 s before the form resets: watched from before
  // the confirmation, polled on a timer.
  const success = page.waitForFunction(
    () => document.querySelector('[data-testid="kb-result"]')?.dataset.state || null,
    null,
    { timeout: INGESTION_MS, polling: 100 }
  );
  await page.getByTestId("kb-confirm").click();
  expect(await (await success).jsonValue()).toBe("success");

  const made = await pollUntil(
    async () => (await api.get("/llms/local")).find((m) => m.name === name) || null,
    { timeoutMs: 15_000, what: `the assistant ${name}` }
  );
  expect(await api.get(`/knowledge_base/${made.id}/status`)).toMatchObject({
    status: "completed",
  });
  return made;
}

/** The stored rows once the last one is the answer to `question`. */
async function rowsAnswering(api, question, id = conversationId) {
  return pollUntil(
    async () => {
      const all = (await api.get(`/conversations/${id}`)).messages;
      const at = all.findIndex((r) => r.sender === "user" && r.content === question);
      return at >= 0 && all[at + 1]?.sender === "llm" && at + 2 === all.length ? all : null;
    },
    { timeoutMs: 20_000, what: `the stored answer to ${JSON.stringify(question)}` }
  );
}

/** The model's two requests for one question: the tool hop, then the answer hop. */
function toolRound(controlDir, question) {
  const hops = turnRequests(readJournal(controlDir)).filter(
    (r) => carrierText(r.body) === question
  );
  expect(hops.map((r) => r.plan)).toEqual(["tool_call", "text"]);
  return hops;
}

/** The tool message the answer hop carried, and the call it answers. */
function toolExchange(answerHop) {
  const messages = answerHop.body.messages;
  const tool = messages.findLast((m) => m.role === "tool");
  const call = messages.flatMap((m) => m.tool_calls || []).find((c) => c.id === tool.tool_call_id);
  return { tool, call };
}

/** Opens the answer's reasoning strip and answers its tool rows' texts. */
async function traceRows(answer) {
  const strip = answer.getByTestId("trace-strip");
  await expect(strip).toHaveAttribute("data-expanded", "false");
  await strip.getByTestId("trace-strip-toggle").click();
  await expect(strip).toHaveAttribute("data-expanded", "true");
  const read = async (kind) =>
    strip.locator(`[data-testid="trace-row"][data-kind="${kind}"]`).allTextContents();
  return { calls: await read("tool_call"), results: await read("tool_result") };
}

test("a model installed through the download path, its tool calls verified", async ({ api }) => {
  model = await provisionModel(api);
  expect(model.supports_tools).toBe(true);
  expect(model.supports_tools_wire).toBe(true);
});

test("the Knowledge Base page is open, its embedding model available", async ({ appPage, api }) => {
  // The window's start, then (macOS) the gate's download: each its own bound.
  test.setTimeout(30_000 + 60_000 + 30_000);
  const status = "/knowledge_base/embedding-model/status";
  await appPage.getByTestId("loading-screen").waitFor({ state: "detached", timeout: 30_000 });
  await appPage.evaluate(() => {
    window.location.hash = "#/erudi/attach_knowledge_base";
  });
  const gate = appPage.getByTestId("embedding-gate");
  if (!(await api.get(status)).available) {
    // macOS only: the gate downloads the e5 snapshot from the Hugging Face
    // mock (download.spec.js asserts that download).
    await expect(gate).toHaveAttribute("data-state", "prompt");
    await gate.getByTestId("embedding-gate-download").click();
    await expect(gate).toHaveAttribute("data-state", "done", { timeout: 60_000 });
    await gate.getByTestId("embedding-gate-close").click();
  }
  await expect(gate).toHaveCount(0);
  expect(await api.get(status)).toMatchObject({ available: true });
});

test("an assistant is made from the model and a document, which is ingested", async ({
  appPage,
  api,
  e2e,
}) => {
  // The ingestion's own bound (measured at 2.3 s on a development machine)
  // and the form's steps around it.
  test.setTimeout(INGESTION_MS + 30_000);
  const document = path.join(e2e.dataRoot, "e2e-documents", "harbour-notes.txt");
  fs.mkdirSync(path.dirname(document), { recursive: true });
  fs.writeFileSync(document, DOCUMENT);

  assistant = await makeAssistant(appPage, api, { modelId: model.id, name: ASSISTANT, document });
  // Its own row over the base model's weights, with the base model's tool calls.
  expect(assistant).toMatchObject({
    is_attached_to_kb: true,
    supports_tools: true,
    supports_tools_wire: true,
  });
  expect(assistant.id).not.toBe(model.id);
});

test("an agentic turn searches the documents and the answer quotes the excerpt", async ({
  appPage,
  api,
  controlDir,
  e2e,
}) => {
  conversationId = await startConversation(appPage, assistant.id, ASK_DOCUMENTS);
  const answer = answers(appPage).last();
  await expect(answer).toHaveAttribute("data-streaming", "false", { timeout: 30_000 });
  await expect(answer).toHaveAttribute("data-error", "false");

  // The tool round, in the reasoning strip: the call, then the excerpt.
  const { calls, results } = await traceRows(answer);
  expect(calls).toHaveLength(1);
  expect(calls[0]).toMatch(/^search_knowledge_base\(/);
  expect(results).toHaveLength(1);
  expect(results[0]).toContain(FACT);

  // What the model received: the knowledge base's tool beside the calculator
  // on the first hop, then the tool's result (the excerpt) on the second,
  // answering the call it made.
  const [toolHop, answerHop] = toolRound(controlDir, ASK_DOCUMENTS);
  // The assistant's conversations carry the shell too (#541).
  expect(toolNames(toolHop.body)).toEqual(["bash", "calculator", "search_knowledge_base"]);
  const { tool, call } = toolExchange(answerHop);
  expect(call.function.name).toBe("search_knowledge_base");
  expect(tool.content).toContain(FACT);
  expect(tool.content).toContain("harbour-notes.txt");

  // The answer quotes the request it got (echo-history), the excerpt included.
  await expect(bubbleOf(answer)).toContainText(FACT);
  await expect(bubbleOf(answer)).toContainText("tools: calculator, search_knowledge_base, bash");

  // Agentic on the model's own verified capability, not on a debug flag.
  const log = new BackendLog(e2e.backendLog).textSince(0);
  expect(log).toContain(
    `Turn mode: agentic KB (kb_id=${assistant.kb_id}, decided_by=per-model verified wire capability`
  );
  expect(log).toContain(
    `Tool search_knowledge_base returned 1 excerpt(s) (kb_id=${assistant.kb_id})`
  );

  // The stored answer keeps the tool round in its trace.
  const stored = await rowsAnswering(api, ASK_DOCUMENTS);
  const trace = stored.at(-1).trace || [];
  expect(trace.filter((e) => e.t === "tool_call").map((e) => e.name)).toEqual([
    "search_knowledge_base",
  ]);
  expect(trace.find((e) => e.t === "tool_result").text).toContain(FACT);
});

test("the calculator answers a tool round on the same agentic conversation", async ({
  appPage,
  api,
  controlDir,
}) => {
  await sendFromComposer(appPage, ASK_CALCULATOR);
  const answer = answers(appPage).last();
  await expect(answer).toHaveAttribute("data-streaming", "false", { timeout: 30_000 });
  await expect(answer).toHaveAttribute("data-error", "false");

  const { calls, results } = await traceRows(answer);
  expect(calls).toEqual([expect.stringMatching(/^calculator\(.*6\*7/)]);
  expect(results).toEqual([expect.stringContaining("42")]);

  const [toolHop, answerHop] = toolRound(controlDir, ASK_CALCULATOR);
  // The assistant's conversations carry the shell too (#541).
  expect(toolNames(toolHop.body)).toEqual(["bash", "calculator", "search_knowledge_base"]);
  const { tool, call } = toolExchange(answerHop);
  expect(call.function.name).toBe("calculator");
  expect(JSON.parse(call.function.arguments)).toEqual({ expression: "6*7" });
  expect(tool.content).toBe("42");
  await expect(bubbleOf(answer)).toContainText('"42"');

  const stored = await rowsAnswering(api, ASK_CALCULATOR);
  const trace = stored.at(-1).trace || [];
  expect(trace.find((e) => e.t === "tool_result")).toMatchObject({
    name: "calculator",
    text: "42",
  });
});

test("an assistant on a cloud model sends it what the search found, and outlives it (CH-V7)", async ({
  appPage,
  api,
  e2e,
}) => {
  test.setTimeout(INGESTION_MS + 90_000);
  const provider = await startProviderMock(path.join(e2e.dataRoot, "e2e-kb-provider"));
  try {
    const added = await api.post("/providers/", {
      name: "Mock provider",
      protocol: "openai",
      base_url: provider.openaiUrl,
      key: PROVIDER_KEY,
    });
    const [{ models }] = await api.get("/providers/picker");
    const cloud = models.find((m) => m.name === "mock-large");
    // The page reads its models as it opens.
    await appPage.evaluate(() => {
      window.location.hash = "#/erudi/settings";
    });
    await expect(appPage.getByTestId("settings-providers")).toBeVisible();
    await appPage.evaluate(() => {
      window.location.hash = "#/erudi/attach_knowledge_base";
    });
    const made = await makeAssistant(appPage, api, {
      modelId: cloud.id,
      name: "Far Assistant",
      document: path.join(e2e.dataRoot, "e2e-documents", "harbour-notes.txt"),
    });
    expect(made).toMatchObject({ provider: { id: added.id }, provider_model: "mock-large" });

    const question =
      'When is the tide? [CLOUD:tool=search_knowledge_base][CLOUD:args={"query": "tide peak"}]';
    const id = await startConversation(appPage, made.id, question);
    const stored = await rowsAnswering(api, question, id);
    expect(stored.at(-1).trace.find((e) => e.t === "tool_result").text).toContain(FACT);
    await expect(appPage.getByTestId("conversation-provider")).toHaveText("Mock provider");
    const sent = provider
      .requests()
      .map(({ body }) => JSON.stringify(body?.messages ?? []))
      .filter((messages) => messages.includes("When is the tide?"));
    expect(sent.some((messages) => messages.includes(FACT))).toBe(true);
    // Searched on this computer once the model asked: not in the question's request.
    expect(sent[0]).not.toContain(FACT);

    await api.delete(`/providers/${added.id}`);
    await appPage.evaluate(() => {
      window.location.hash = "#/erudi/models";
    });
    const orphan = appPage.locator(
      `[data-testid="installed-model-row"][data-model-id="${made.id}"]`
    );
    const language = await windowLanguage(appPage);
    await expect(orphan).toContainText(localeText(language, "models:card.modelGone"));
    await orphan.getByTitle(localeText(language, "models:card.rebindTitle")).click();
    // The group installed the model twice: either will do.
    await orphan.getByRole("button", { name: model.name, exact: true }).first().click();
    await expect(orphan).toContainText(
      localeText(language, "models:card.usesWeightsOf", { name: model.name })
    );
    expect((await api.get(`/conversations/${id}`)).llm_id).toBe(made.id);
    await api.delete(`/llms/${made.id}`);
  } finally {
    await provider.stop();
  }
});

test("the Settings show the embedding model, and delete it where it was downloaded", async ({
  appPage,
  api,
}) => {
  // (macOS) the deletion, then the model downloaded again for what follows.
  test.setTimeout(30_000 + 60_000);
  const status = "/knowledge_base/embedding-model/status";
  await appPage.evaluate(() => {
    window.location.hash = "#/erudi/settings";
  });
  const line = appPage.getByTestId("embedding-model-status");
  const button = appPage.getByTestId("embedding-model-delete");
  await expect(line).toBeVisible();

  if ((await api.get("/knowledge_base/embedding-model")).bundled) {
    // Windows and Linux: the model ships with the app.
    await expect(line).toHaveAttribute("data-state", "bundled");
    await expect(button).toHaveCount(0);
    return;
  }
  await expect(line).toHaveAttribute("data-state", "present");
  await button.click();
  const language = await windowLanguage(appPage);
  await expect(appPage.getByRole("dialog")).toContainText(
    localeText(language, "settings:embeddingModel.confirm.knowledgeBases_one", { count: 1 })
  );
  await appPage.getByTestId("embedding-model-dialog-confirm").click();
  await expect(line).toHaveAttribute("data-state", "absent");
  await expect(button).toHaveCount(0);
  expect(await api.get(status)).toMatchObject({ available: false });

  await api.post("/knowledge_base/embedding-model/download");
  await pollUntil(async () => ((await api.get(status)).available ? true : null), {
    timeoutMs: 60_000,
    what: "the embedding model downloaded again",
  });
});
