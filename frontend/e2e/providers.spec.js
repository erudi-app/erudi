/**
 * providers: cloud models (QA-SCENARIOS.md, "Cloud providers"; the CH-V
 * scenarios of the `cloud_models` capability in
 * backend/tests/quality/coverage.json), against a provider double this spec
 * starts (helpers/providerMock.js):
 *
 * - a provider tried then added from Settings: its key in the credential store
 *   (here the launcher's file), in no log; its newest models in the picker
 *   (CH-V1);
 * - a conversation on one of its models: the provider named, nothing said to
 *   leave a double that runs on this very computer, an answer, and one the
 *   provider cut, which the next message goes on from (CH-V2);
 * - a cloud answer while the computer's own engine is held by another
 *   conversation (CH-V3);
 * - the global memory kept from a cloud model until its switch is on (CH-V4);
 * - a failure said in the user's words, and a provider that is gone greyed in
 *   the picker (CH-V5);
 * - the provider deleted: its key goes, its conversation stays and asks for a
 *   model (CH-V6).
 */
import fs from "node:fs";
import path from "node:path";
import { openNewChat, sendFromComposer, startConversation } from "./helpers/conversation";
import { localeText, windowLanguage } from "./helpers/locales";
import { releaseHold, waitForHold } from "./helpers/mockControl";
import { pollUntil } from "./helpers/poll";
import { PROVIDER_KEY, startProviderMock } from "./helpers/providerMock";
import { provisionModel } from "./helpers/provision";
import { expect, test } from "./fixtures";

test.describe.configure({ mode: "serial" });

const NAME = "Mock provider";

let provider = null;
let cloudModel = null;
let conversationId = null;

test.beforeAll(async ({ e2e }) => {
  provider = await startProviderMock(path.join(e2e.dataRoot, "e2e-provider"));
});
test.afterAll(async () => {
  await provider?.stop();
});

const secrets = (e2e) => {
  const file = path.join(e2e.dataRoot, "mock-keyring.json");
  return fs.existsSync(file) ? fs.readFileSync(file, "utf8") : "";
};

async function openSettings(page) {
  await page.evaluate(() => {
    window.location.hash = "#/erudi/settings";
  });
  const card = page.getByTestId("settings-providers");
  await expect(card).toBeVisible();
  return card;
}

/** The answer to `question` in the conversation, once stored. */
const storedAnswer = (api, id, question) =>
  pollUntil(
    async () => {
      const { messages } = await api.get(`/conversations/${id}`);
      const last = messages.at(-1);
      return last?.sender === "llm" && messages.at(-2)?.content === question ? last.content : null;
    },
    { timeoutMs: 30_000, what: `the stored answer to ${JSON.stringify(question)}` }
  );

test("a provider is tried, added, and its models join the picker (CH-V1)", async ({
  appPage,
  api,
  e2e,
}) => {
  const card = await openSettings(appPage);
  const lang = await windowLanguage(appPage);
  await card.getByTestId("provider-add").click();
  await card.getByTestId("provider-protocol-anthropic").click();
  await card.getByTestId("provider-name").fill(NAME);
  await card.getByTestId("provider-url").fill(provider.anthropicUrl);
  await card.getByTestId("provider-key").fill("sk-not-the-key-1234");
  await card.getByTestId("provider-test").click();
  await expect(card.getByTestId("provider-test-result")).toHaveText(
    localeText(lang, "providers:reasons.cloud_key_refused")
  );
  await card.getByTestId("provider-key").fill(PROVIDER_KEY);
  await card.getByTestId("provider-save").click();

  const row = card.getByTestId("provider-row");
  await expect(row).toContainText("sk-...0000");
  await expect(row.getByTestId("provider-model")).toHaveCount(6);
  expect(secrets(e2e)).toContain(PROVIDER_KEY);
  // Its window and its interface wrote no key anywhere they log.
  const logs = path.join(e2e.dataRoot, "logs");
  for (const name of fs.readdirSync(logs)) {
    expect(fs.readFileSync(path.join(logs, name), "utf8"), name).not.toContain(PROVIDER_KEY);
  }

  const [listed] = await api.get("/providers/picker");
  expect(listed.models.filter((model) => model.in_picker)).toHaveLength(5);
  cloudModel = listed.models.find((model) => model.name === "Mock Large");
  await openNewChat(appPage, cloudModel.id);
  await expect(appPage.getByTestId("home-model-place")).toHaveText(NAME);
  await appPage.getByTestId("home-model-picker").click();
  await expect(appPage.getByTestId("model-section").last()).toContainText(NAME);
  await appPage.keyboard.press("Escape");
});

test("a conversation answers on it and says where it runs (CH-V2)", async ({ appPage, api }) => {
  const question = "Say hello [CLOUD:think][CLOUD:tokens=3]";
  conversationId = await startConversation(appPage, cloudModel.id, question);
  expect(await storedAnswer(api, conversationId, question)).toBe("tok1 tok2 tok3");
  await expect(appPage.getByTestId("conversation-provider")).toHaveText(NAME);
  // The double is on this very computer: nothing left it.
  await expect(appPage.getByTestId("conversation-leaves")).toHaveCount(0);

  const cut = "Count [CLOUD:end]";
  const id = await startConversation(appPage, cloudModel.id, cut);
  expect(await storedAnswer(api, id, cut)).toContain("tok1 tok2");
  await sendFromComposer(appPage, "go on");
  expect(await storedAnswer(api, id, "go on")).toBe("tok1 tok2 tok3 tok4 tok5");
  const asked = provider.requests().filter(({ body }) => JSON.stringify(body).includes("go on"));
  expect(JSON.stringify(asked.at(-1).body)).toContain("tok1 tok2");
});

test("it answers while this computer's engine answers elsewhere (CH-V3)", async ({
  appPage,
  api,
  controlDir,
}) => {
  const local = await provisionModel(api);
  const held = "Held here [MOCK:answer-hold=beside-cloud][MOCK:tokens=2]";
  const localId = await startConversation(appPage, local.id, held);
  await waitForHold(controlDir, "beside-cloud");
  const question = "Meanwhile [CLOUD:tokens=4]";
  const id = await startConversation(appPage, cloudModel.id, question);
  expect(await storedAnswer(api, id, question)).toBe("tok1 tok2 tok3 tok4");
  releaseHold(controlDir, "beside-cloud");
  expect(await storedAnswer(api, localId, held)).toBe("tok1 tok2");
});

test("the global memory stays here until its switch is on (CH-V4)", async ({
  appPage,
  api,
  e2e,
}) => {
  const memory = path.join(e2e.dataRoot, "data", "home", "memory");
  fs.mkdirSync(memory, { recursive: true });
  fs.writeFileSync(path.join(memory, "e2ecld.md"), "The office is in Lyon\nThird floor\n");
  const systemOf = async (question) => {
    const id = await startConversation(appPage, cloudModel.id, question);
    await storedAnswer(api, id, question);
    const sent = provider.requests().filter(({ body }) => body?.messages);
    return JSON.stringify(sent.filter(({ body }) => JSON.stringify(body).includes(question)));
  };
  expect(await systemOf("Where, before?")).not.toContain("The office is in Lyon");

  await openSettings(appPage);
  await appPage.getByTestId("memory-cloud").getByRole("switch").click();
  await pollUntil(async () => (await api.get("/user_settings/")).cloud_memory_enabled || null, {
    timeoutMs: 10_000,
    what: "the switch to be saved",
  });
  expect(await systemOf("Where, after?")).toContain("The office is in Lyon");
});

test("a failure is said in plain words, a provider that is gone is greyed (CH-V5)", async ({
  appPage,
  api,
}) => {
  const lang = await windowLanguage(appPage);
  await startConversation(appPage, cloudModel.id, "Too many [CLOUD:status=429]");
  await expect(
    appPage.getByText(localeText(lang, "chat:curated.cloud_rate_limited", { provider: NAME }))
  ).toBeVisible({ timeout: 30_000 });

  await provider.stop();
  provider = null;
  await sendFromComposer(appPage, "Anyone there?");
  await expect(
    appPage.getByText(localeText(lang, "chat:curated.cloud_unreachable", { provider: NAME }))
  ).toBeVisible({ timeout: 60_000 });
  await appPage.getByTestId("conversation-model-picker").click();
  await expect(appPage.getByTestId("model-section").last()).toContainText(
    localeText(lang, "chat:cloud.unreachable")
  );
  await appPage.keyboard.press("Escape");
  expect((await api.get("/providers/picker"))[0].reachable).toBe(false);
});

test("deleted, its key goes and its conversation asks for a model (CH-V6)", async ({
  appPage,
  api,
  e2e,
}) => {
  const card = await openSettings(appPage);
  await card.getByTestId("provider-menu").click();
  await card.getByTestId("provider-delete").click();
  await appPage.getByTestId("provider-delete-dialog-confirm").click();
  await expect(card.getByTestId("provider-row")).toHaveCount(0);
  expect(secrets(e2e)).not.toContain(PROVIDER_KEY);
  const conversation = await api.get(`/conversations/${conversationId}`);
  expect(conversation.llm_id).toBeNull();
  expect(conversation.messages).toHaveLength(2);
});
