/**
 * approvals: the permissions of the agent's tools (QA-SCENARIOS.md,
 * "Permissions of the agent's tools"; the CH-P scenarios of
 * backend/tests/quality/coverage.json). The calculator is set to Ask
 * through the API, so a turn whose tool step calls it (`[MOCK:tool=calculator]`)
 * pauses on an approval card: allowed once, it runs and the answer goes on
 * (CH-P1); refused with a reason, the model reads the reason in place of the
 * result and the calculator never runs (CH-P2); Stop refuses it without
 * calling the model again (CH-P3); "Always allow" writes a global Allow rule
 * and the next call runs without a card (CH-P4); the Settings card and the
 * `/permissions` window change the rules and the mode, and a call Never ask
 * lets through carries its note (CH-P5). The first launch ends with a card
 * waiting; the second finds it closed as an interrupted request, and the
 * conversation goes on (CH-P6).
 *
 * A tool step needs a turn that carries tools: a plain conversation carries
 * none (backend `kb_mode.plan_turn`), so the turns run on a Knowledge Base
 * assistant (`provisionKnowledgeBaseAssistant`: the calculator and the
 * knowledge-base search).
 */
import fs from "node:fs";
import path from "node:path";
import { sendFromComposer, startConversation, turnRequests } from "./helpers/conversation";
import { readE2eEnvironment } from "./helpers/environment";
import { readJournal } from "./helpers/mockControl";
import { pollUntil } from "./helpers/poll";
import { provisionKnowledgeBaseAssistant, provisionModel } from "./helpers/provision";
import { keepForRelaunch, keptFromFirstLaunch, onLaunch } from "./helpers/relaunch";
import { expect, test } from "./fixtures";

test.describe.configure({ mode: "serial" });

const launch = readE2eEnvironment(process.env);
const KEPT = "approvals";
const INTERRUPTED = "[The answer was interrupted.]";
const WAITING_FOR_APPROVAL = "[Waiting for the user's approval.]";
const tokens = (n) => Array.from({ length: n }, (_, i) => `tok${i + 1}`).join(" ");

const card = (page) => page.getByTestId("approval-card");
const lines = (page) => page.getByTestId("approval-line");
const conversationOf = (api, id) => api.get(`/conversations/${id}`);

/**
 * The stored rows of `id` once the last one answers `question`: no card waits
 * and the answer row no longer holds the pending line (a resumed answer is
 * written when its turn ends, after its card's rows have flipped).
 */
async function answered(api, id, question) {
  return pollUntil(
    async () => {
      const conversation = await conversationOf(api, id);
      const all = conversation.messages;
      const at = all.findIndex((r) => r.sender === "user" && r.content === question);
      const last = all.at(-1);
      const settled =
        last?.sender === "llm" && !String(last.content ?? "").includes(WAITING_FOR_APPROVAL);
      return at >= 0 && settled && !conversation.pending_approval ? all : null;
    },
    { timeoutMs: 30_000, what: `the stored answer to ${JSON.stringify(question)}` }
  );
}

/** The card waiting in `id`, once the backend holds it. */
async function waitingCard(api, id) {
  return pollUntil(async () => (await conversationOf(api, id)).pending_approval, {
    timeoutMs: 30_000,
    what: `the approval card of conversation ${id}`,
  });
}

async function setRule(api, decision) {
  await api.put("/permissions/", { rules: [{ tool_key: "calculator", decision }] });
}

onLaunch(launch, 1, () => {
  let assistant = null;
  let conversationId = null;

  test("an assistant that carries the calculator, set to Ask", async ({ api, e2e }) => {
    const model = await provisionModel(api);
    const folder = path.join(e2e.dataRoot, "e2e-approvals");
    fs.mkdirSync(folder, { recursive: true });
    const notes = path.join(folder, "notes.txt");
    fs.writeFileSync(notes, "The invoice is due on the first of the month.\n");
    assistant = await provisionKnowledgeBaseAssistant(api, model, {
      name: "Approvals Notes",
      paths: [notes],
    });
    await setRule(api, "ask");
    const rules = (await api.get("/permissions/")).rules;
    expect(rules.find((r) => r.tool_key === "calculator").decision).toBe("ask");
  });

  test("a call the rules ask about waits on a card, and Allow once runs it (CH-P1)", async ({
    appPage,
    api,
  }) => {
    const question = "Compute it [MOCK:tool=calculator][MOCK:tokens=3]";
    conversationId = await startConversation(appPage, assistant.id, question);

    await expect(card(appPage)).toBeVisible({ timeout: 30_000 });
    await expect(appPage.getByTestId("approval-card-call")).toContainText("6*7");
    await expect(appPage.getByTestId("approval-card-explanation")).toContainText("6*7");
    const pending = await waitingCard(api, conversationId);
    expect(pending.calls.map((c) => c.tool)).toEqual(["calculator"]);
    await expect(card(appPage)).toHaveAttribute("data-approval-id", pending.approval_id);
    // While the card waits, the composer takes text but does not send.
    await appPage.getByTestId("composer-input").fill("not yet");
    await expect(appPage.getByTestId("composer-send")).toBeDisabled();
    await appPage.getByTestId("composer-input").fill("");

    await appPage.getByTestId("approval-allow-once").click();

    const rows = await answered(api, conversationId, question);
    expect(rows.at(-1).content).toBe(tokens(3));
    const trace = rows.at(-1).trace.map((e) => e.t);
    expect(trace).toEqual(expect.arrayContaining(["approval_request", "approval_decision"]));
    await expect(card(appPage)).toHaveCount(0);
    await expect(lines(appPage).last()).toHaveAttribute("data-decision", "allowed");
    await expect(lines(appPage).last()).toHaveAttribute("data-scope", "once");
  });

  test("a refusal with a reason reaches the model and the tool never runs (CH-P2)", async ({
    appPage,
    api,
  }) => {
    const question = "Compute again [MOCK:tool=calculator][MOCK:echo-history]";
    await sendFromComposer(appPage, question);
    await expect(card(appPage)).toBeVisible({ timeout: 30_000 });

    await appPage.getByTestId("approval-refuse-reason-toggle").click();
    await appPage.getByTestId("approval-refuse-reason-input").fill("not now");
    await appPage.getByTestId("approval-refuse-reason-submit").click();

    const rows = await answered(api, conversationId, question);
    // The model read the refusal in place of the calculator's result (the
    // last tool line of the request it echoed).
    const toolLines = rows
      .at(-1)
      .content.split("\n")
      .filter((line) => / tool id=/.test(line));
    expect(toolLines.at(-1)).toContain("Refused by the user: not now");
    await expect(lines(appPage).last()).toHaveAttribute("data-decision", "refused");
    await expect(appPage.getByTestId("approval-line-reason").last()).toContainText("not now");
  });

  test("Stop refuses the waiting card without calling the model again (CH-P3)", async ({
    appPage,
    api,
    controlDir,
  }) => {
    const question = "Once more [MOCK:tool=calculator][MOCK:tokens=2]";
    await sendFromComposer(appPage, question);
    await expect(card(appPage)).toBeVisible({ timeout: 30_000 });
    const before = turnRequests(readJournal(controlDir)).length;

    await appPage.getByTestId("composer-stop").click();

    const rows = await answered(api, conversationId, question);
    expect(rows.at(-1).content).toBe(INTERRUPTED);
    const decision = rows
      .at(-1)
      .trace.filter((e) => e.t === "approval_decision")
      .at(-1);
    expect([decision.decision, decision.by]).toEqual(["refused", "stop"]);
    await expect(lines(appPage).last()).toHaveAttribute("data-by", "stop");
    expect(turnRequests(readJournal(controlDir)).length).toBe(before);
  });

  test("Always allow writes a global rule and the next call runs without a card (CH-P4)", async ({
    appPage,
    api,
  }) => {
    const question = "Always [MOCK:tool=calculator][MOCK:tokens=2]";
    await sendFromComposer(appPage, question);
    await expect(card(appPage)).toBeVisible({ timeout: 30_000 });

    await appPage.getByTestId("approval-allow-always").click();

    await answered(api, conversationId, question);
    const rules = (await api.get("/permissions/")).rules;
    expect(rules.find((r) => r.tool_key === "calculator").decision).toBe("allow");
    const next = "Without asking [MOCK:tool=calculator][MOCK:tokens=2]";
    await sendFromComposer(appPage, next);
    const rows = await answered(api, conversationId, next);
    expect(rows.at(-1).content).toBe(tokens(2));
    expect(rows.at(-1).trace.map((e) => e.t)).not.toContain("approval_request");
  });

  test("the Settings card and /permissions change the rules and the mode (CH-P5)", async ({
    appPage,
    api,
  }) => {
    await appPage.evaluate(() => {
      window.location.hash = "#/erudi/settings";
    });
    const rule = appPage.locator('[data-testid="permission-rule"][data-tool-key="calculator"]');
    await expect(appPage.getByTestId("settings-permissions")).toBeVisible();
    await rule.getByTestId("permission-rule-ask").click();
    await pollUntil(
      async () =>
        (await api.get("/permissions/")).rules.find((r) => r.tool_key === "calculator").decision ===
        "ask"
          ? true
          : null,
      { timeoutMs: 10_000, what: "the calculator rule back on Ask" }
    );
    await expect(rule.getByTestId("permission-rule-ask")).toHaveAttribute("aria-pressed", "true");

    await appPage.evaluate((id) => {
      window.location.hash = `#/erudi/conversations/${id}`;
    }, conversationId);
    await sendFromComposer(appPage, "/permissions");
    const window_ = appPage.getByTestId("permissions-window");
    await expect(window_).toBeVisible();
    await window_.getByTestId("conversation-permission-mode-never_ask").click();
    await pollUntil(
      async () =>
        (await api.get(`/conversations/${conversationId}/permissions`)).mode === "never_ask"
          ? true
          : null,
      { timeoutMs: 10_000, what: "the conversation's mode on Never ask" }
    );
    await appPage.keyboard.press("Escape");

    const question = "No card in this mode [MOCK:tool=calculator][MOCK:tokens=2]";
    await sendFromComposer(appPage, question);
    const rows = await answered(api, conversationId, question);
    const call = rows.at(-1).trace.find((e) => e.t === "tool_call");
    expect(call.permission).toBe("never_ask");
    await expect(appPage.getByTestId("tool-permission-note").last()).toHaveAttribute(
      "data-permission",
      "never_ask"
    );
    await api.put(`/conversations/${conversationId}/permissions`, { mode: null });
  });

  test("a card still waits when the app quits", async ({ appPage, api, e2e }) => {
    const question = "Waiting at the quit [MOCK:tool=calculator][MOCK:tokens=2]";
    await sendFromComposer(appPage, question);
    await expect(card(appPage)).toBeVisible({ timeout: 30_000 });
    const pending = await waitingCard(api, conversationId);
    const listed = (await api.get("/conversations/")).find((c) => c.id === conversationId);
    expect(listed.approval_pending).toBe(true);
    keepForRelaunch(e2e.dataRoot, KEPT, {
      conversationId,
      approvalId: pending.approval_id,
      question,
    });
  });
});

onLaunch(launch, 2, () => {
  test("a card left waiting at the quit comes back as an interrupted request (CH-P6)", async ({
    appPage,
    api,
    e2e,
  }) => {
    const kept = keptFromFirstLaunch(e2e.dataRoot, KEPT);
    const conversation = await conversationOf(api, kept.conversationId);
    expect(conversation.pending_approval).toBeNull();
    const last = conversation.messages.at(-1);
    expect(last.content).toBe(INTERRUPTED);
    const decision = last.trace.filter((e) => e.t === "approval_decision").at(-1);
    expect([decision.approval_id, decision.decision, decision.by]).toEqual([
      kept.approvalId,
      "interrupted",
      "quit",
    ]);

    await appPage.evaluate((id) => {
      window.location.hash = `#/erudi/conversations/${id}`;
    }, kept.conversationId);
    await expect(lines(appPage).last()).toHaveAttribute("data-decision", "interrupted");
    await expect(card(appPage)).toHaveCount(0);

    // The conversation goes on.
    const next = "And now? [MOCK:tokens=2]";
    await sendFromComposer(appPage, next);
    const rows = await answered(api, kept.conversationId, next);
    expect(rows.at(-1).content).toBe(tokens(2));
  });
});
