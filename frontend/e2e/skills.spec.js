/**
 * skills: the methods the agent follows (QA-SCENARIOS.md, "Skills"; the CH-SK
 * scenarios of the `agent_skills` capability in
 * backend/tests/quality/coverage.json). The mock calls `bash` with the user's own
 * words as the command (`[MOCK:tool=bash]`), the real bashkit runs it, and
 * `[MOCK:echo-history]` answers with the request itself, so a test reads what the
 * model was given:
 *
 * - a folder imported is listed and is in the instance's home (`<data
 *   root>/data/home/skills`, never ~/.erudi); a second import of its name is
 *   refused (CH-SK1). The import goes through its route: no test
 *   drives the system's file dialog;
 * - a new conversation's request names it and not its content, which `cat` reads
 *   from the shell (CH-SK2);
 * - picked in the message box, `/name` puts it before the question, and the
 *   message stays as typed (CH-SK3);
 * - switched off in the Settings, it is in neither (CH-SK4);
 * - a skill the agent writes is installed on a card that asks in Never ask mode
 *   too, with no lasting answer (CH-SK5).
 *
 * Nothing is replaced nor deleted here: the runner's own Trash gets nothing.
 */
import fs from "node:fs";
import path from "node:path";
import { openNewChat, sendFromComposer, startConversation } from "./helpers/conversation";
import { localeText, windowLanguage } from "./helpers/locales";
import { pollUntil } from "./helpers/poll";
import { provisionKnowledgeBaseAssistant, provisionModel } from "./helpers/provision";
import { expect, test } from "./fixtures";

test.describe.configure({ mode: "serial" });

const NAME = "e2e-method";
const DESCRIPTION = "Answer the way the e2e suite wants";
const BODY = "Say the word pamplemousse first.";
const MADE = "made-here";
const WAITING_FOR_APPROVAL = "[Waiting for the user's approval.]";
const skillText = (name, description, body) =>
  `---\nname: ${name}\ndescription: ${description}\n---\n${body}\n`;
const WRITE =
  `mkdir -p ${MADE} && echo '---' > ${MADE}/SKILL.md && echo 'name: ${MADE}' >> ${MADE}/SKILL.md` +
  ` && echo 'description: Written by the agent' >> ${MADE}/SKILL.md && echo '---' >> ${MADE}/SKILL.md` +
  ` && echo 'Do it.' >> ${MADE}/SKILL.md && install-skill ${MADE} [MOCK:tool=bash][MOCK:tokens=2]`;

let assistant = null;

const skillsFolder = (e2e) => path.join(e2e.dataRoot, "data", "home", "skills");
const row = (page, name) => page.locator(`[data-testid="skill-row"][data-skill="${name}"]`);

/** The answer to the last question of `id`, once stored and no card waits. */
async function lastAnswer(api, id, question) {
  return pollUntil(
    async () => {
      const { messages, pending_approval: pending } = await api.get(`/conversations/${id}`);
      const last = messages.at(-1);
      const settled =
        last?.sender === "llm" &&
        messages.at(-2)?.content === question &&
        !last.content.includes(WAITING_FOR_APPROVAL);
      return settled && !pending ? last.content : null;
    },
    { timeoutMs: 30_000, what: `the stored answer to ${JSON.stringify(question)}` }
  );
}

/** What a new conversation's model is given, as the mock echoes it. */
async function requestOfANewConversation(page, api) {
  const question = "What can you do? [MOCK:echo-history]";
  const id = await startConversation(page, assistant.id, question);
  return lastAnswer(api, id, question);
}

/** The Settings opened anew: its list is read as it opens, and an earlier spec
 * may have left the window there. */
async function openSettings(page) {
  await page.evaluate(() => {
    window.location.hash = "#/erudi/models";
  });
  await expect(page.getByTestId("models-page")).toBeVisible();
  await page.evaluate(() => {
    window.location.hash = "#/erudi/settings";
  });
  const skills = page.getByTestId("settings-skills");
  await expect(skills).toBeVisible();
  return skills;
}

test("an assistant whose turns carry the shell", async ({ api, e2e }) => {
  const model = await provisionModel(api);
  const source = path.join(e2e.dataRoot, "e2e-skills");
  fs.mkdirSync(source, { recursive: true });
  const document = path.join(source, "skills-notes.txt");
  fs.writeFileSync(document, "A skill is a folder.\n");
  assistant = await provisionKnowledgeBaseAssistant(api, model, {
    name: "Skills Notes",
    paths: [document],
  });
});

test("an imported skill is listed, and its name is not taken twice (CH-SK1)", async ({
  appPage,
  api,
  e2e,
}) => {
  const source = path.join(e2e.dataRoot, "e2e-skills", NAME);
  fs.mkdirSync(source, { recursive: true });
  fs.writeFileSync(path.join(source, "SKILL.md"), skillText(NAME, DESCRIPTION, BODY));
  const made = await api.post("/skills/import", { path: source, replace: false });
  expect(made).toMatchObject({ name: NAME, origin: "imported", enabled: true });
  expect(fs.existsSync(path.join(skillsFolder(e2e), NAME, "SKILL.md"))).toBe(true);
  await expect(api.post("/skills/import", { path: source, replace: false })).rejects.toThrow(/409/);

  await openSettings(appPage);
  const lang = await windowLanguage(appPage);
  await expect(row(appPage, NAME)).toContainText(DESCRIPTION);
  await expect(row(appPage, NAME)).toContainText(localeText(lang, "skills:origin.imported"));
  await expect(row(appPage, "skill-creator")).toContainText(
    localeText(lang, "skills:origin.built_in")
  );
  await expect(row(appPage, "skill-creator").getByTestId("skill-delete")).toHaveCount(0);
});

test("a new conversation reads its name, and its content from the shell (CH-SK2)", async ({
  appPage,
  api,
}) => {
  const given = await requestOfANewConversation(appPage, api);
  expect(given).toContain(`- ${NAME}: ${DESCRIPTION}`);
  expect(given).not.toContain(BODY);

  const read = `cat /erudi/skills/${NAME}/SKILL.md [MOCK:tool=bash][MOCK:tokens=2]`;
  const id = await startConversation(appPage, assistant.id, read);
  await lastAnswer(api, id, read);
  const { messages } = await api.get(`/conversations/${id}`);
  expect(JSON.stringify(messages.at(-1).trace)).toContain("pamplemousse");
  await expect(appPage.getByTestId("approval-card")).toHaveCount(0);
});

test("named in the message box, it goes with the question (CH-SK3)", async ({ appPage, api }) => {
  await openNewChat(appPage, assistant.id);
  const composer = appPage.getByTestId("composer-input");
  await composer.fill("/e2e-m");
  await appPage.locator(`[role="option"][data-command="${NAME}"]`).click();
  await expect(composer).toHaveValue(`/${NAME} `);

  const question = `/${NAME} now [MOCK:echo-history]`;
  const id = await startConversation(appPage, assistant.id, question);
  // Stored as typed; the model read the skill before it.
  expect(await lastAnswer(api, id, question)).toContain(BODY);
});

test("switched off, neither the model nor the message box has it (CH-SK4)", async ({
  appPage,
  api,
}) => {
  await openSettings(appPage);
  await row(appPage, NAME).getByRole("switch").click();
  await pollUntil(
    async () => {
      const { items } = await api.get("/skills/");
      return items.find((one) => one.name === NAME).enabled === false ? true : null;
    },
    { timeoutMs: 10_000, what: "the skill switched off" }
  );
  expect(await requestOfANewConversation(appPage, api)).not.toContain(NAME);
  await appPage.getByTestId("composer-input").fill("/");
  await expect(appPage.locator('[data-command="skill-creator"]')).toBeVisible();
  await expect(appPage.locator(`[data-command="${NAME}"]`)).toHaveCount(0);
  await appPage.getByTestId("composer-input").fill("");
});

test("one the agent writes waits on a card, in Never ask too (CH-SK5)", async ({
  appPage,
  api,
  e2e,
}) => {
  const installed = path.join(skillsFolder(e2e), MADE, "SKILL.md");
  const { mode } = await api.get("/permissions/");
  await api.put("/permissions/", { mode: "never_ask" });
  try {
    const card = appPage.getByTestId("approval-card");
    const id = await startConversation(appPage, assistant.id, WRITE);
    await expect(card).toBeVisible({ timeout: 30_000 });
    const lang = await windowLanguage(appPage);
    await expect(card).toContainText(localeText(lang, "permissions:card.titleSkill"));
    const skill = appPage.getByTestId("approval-card-skill");
    await expect(skill).toContainText("Written by the agent");
    await expect(skill).toContainText("SKILL.md");
    await expect(appPage.getByTestId("approval-allow-always")).toHaveCount(0);
    await expect(appPage.getByTestId("approval-allow-conversation")).toHaveCount(0);
    await appPage.getByTestId("approval-refuse").click();
    await lastAnswer(api, id, WRITE);
    expect(fs.existsSync(installed)).toBe(false);

    await sendFromComposer(appPage, WRITE);
    await expect(card).toBeVisible({ timeout: 30_000 });
    await appPage.getByTestId("approval-allow-once").click();
    await lastAnswer(api, id, WRITE);
    expect(fs.readFileSync(installed, "utf8")).toBe(
      skillText(MADE, "Written by the agent", "Do it.")
    );
  } finally {
    await api.put("/permissions/", { mode });
  }
  await openSettings(appPage);
  await expect(row(appPage, MADE)).toContainText(
    localeText(await windowLanguage(appPage), "skills:origin.conversation")
  );
});
