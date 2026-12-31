// @vitest-environment jsdom
// The Arena's sides are ephemeral conversations answered by the conversations'
// turn store: these tests run the two real stores over an in-memory backend.
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";

const { logMock, client } = vi.hoisted(() => ({
  logMock: { log: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() },
  client: { fetch: null },
}));
vi.mock("../../utils/logger", () => ({ createLogger: () => logMock, log: logMock }));
vi.mock("../../services/api/client", () => ({
  default: { get: vi.fn(async () => []) },
  tracedFetch: (...args) => client.fetch(...args),
}));

import {
  addPanel,
  dismissEngineFailure,
  forgetSamplingFor,
  getArenaSnapshot,
  getArenaStatus,
  initArena,
  leaveArena,
  newComparison,
  onArenaEnded,
  rememberModel,
  rememberSetting,
  removePanel,
  reopenArenaAfterRestart,
  reopenPanel,
  resetArenaStore,
  returnArenaPrompt,
  returnLastArenaPrompt,
  sendArena,
  setArenaViewing,
  stopArena,
  takeBackArena,
} from "./arenaStore";
import {
  answerApproval,
  edit,
  getSnapshot,
  getStatuses,
  holdForBackendRestart,
  onTurnEnded,
  resetTurnStore,
  resumeAfterBackendRestart,
  send,
} from "./turnStore";
import { getSlotHolder } from "./engineSlot";
import { forgetSuccessors, rememberSuccessor } from "../modelSuccessors";
import {
  ARENA_DRAFT_KEY,
  mergeRestoredText,
  resetComposerDrafts,
  takeRestores,
} from "../composerDrafts";
import { createConversationAttentionSource } from "../attention/conversationAttentionSource";
import { makeConversationBackend } from "../../test/conversationBackend";

const MODELS = [
  { id: 1, name: "alpha" },
  { id: 2, name: "beta" },
];
const CALL = { tool_call_id: "c1", tool: "web_search", tool_key: "web_search", args: {} };

let backend;

const settle = async () => {
  for (let i = 0; i < 12; i += 1) {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
};
const sides = () => getArenaSnapshot().panels.map((panel) => panel.conversationId);
const restored = () => takeRestores(ARENA_DRAFT_KEY).map((content) => content.text);
// What the composer ends up with (QuestionInput puts each restore on top).
const composerText = () => restored().reduce((text, back) => mergeRestoredText(text, back), "");
const lastTurn = () => backend.turns.at(-1);

async function openArena(models = MODELS) {
  backend.state.models = models;
  initArena(models);
  await settle();
  return sides();
}

beforeEach(() => {
  resetTurnStore();
  resetArenaStore();
  forgetSuccessors();
  resetComposerDrafts();
  vi.clearAllMocks();
  backend = makeConversationBackend();
  client.fetch = backend.fetch;
});

afterEach(() => {
  resetTurnStore();
  resetArenaStore();
});

describe("the sides", () => {
  it("opens one ephemeral conversation per panel, on the first two models", async () => {
    const [a, b] = await openArena();
    expect(a).not.toBe(b);
    expect(backend.conversations.get(a)).toMatchObject({ llm_id: 1, ephemeral: true });
    expect(backend.conversations.get(b)).toMatchObject({ llm_id: 2, ephemeral: true });
  });

  it("takes a cloud model by itself only when no model is installed", async () => {
    const cloud = { id: 9, name: "far", provider: { id: 1, name: "Mock" } };
    await openArena([cloud, MODELS[0]]);
    expect(getArenaSnapshot().panels.map((panel) => panel.llmId)).toEqual([1, 1]);
    resetArenaStore();
    await openArena([cloud]);
    expect(getArenaSnapshot().panels.map((panel) => panel.llmId)).toEqual([9, 9]);
  });

  it("keeps the sides when the page reads the models again", async () => {
    const before = await openArena();
    initArena(MODELS);
    await settle();
    expect(sides()).toEqual(before);
  });

  it("opens a side built with no model once one is installed", async () => {
    await openArena([]);
    expect(sides()).toEqual([null, null]);
    initArena([MODELS[0]]);
    await settle();
    expect(sides().every(Boolean)).toBe(true);
  });

  it("adds up to four panels, and deletes a removed one's conversation, never the last", async () => {
    await openArena();
    addPanel();
    addPanel();
    await settle();
    expect(addPanel()).toBe(null);
    const [gone, , , last] = sides();
    const ids = getArenaSnapshot().panels.map((panel) => panel.id);
    ids.forEach(removePanel);
    await settle();
    expect(sides()).toEqual([last]);
    expect(backend.conversations.has(gone)).toBe(false);
    expect(backend.conversations.size).toBe(1);
  });

  it("deletes the conversation of a panel removed while it was being created", async () => {
    initArena(MODELS);
    removePanel(getArenaSnapshot().panels[0].id);
    await settle();
    expect(backend.conversations.size).toBe(1);
  });

  it("says a side could not be created, and creates it on a retry", async () => {
    backend.state.failCreate = true;
    await openArena();
    const [panel] = getArenaSnapshot().panels;
    expect(panel).toMatchObject({ openFailed: true, conversationId: null });
    sendArena({ question: "nowhere to go" });
    await settle();
    expect(backend.turns).toHaveLength(0);

    backend.state.failCreate = false;
    reopenPanel(panel.id);
    await settle();
    expect(sides()[0]).toBeTruthy();
  });

  it("starts a new comparison on the same models, with what the user set and nothing else", async () => {
    const before = await openArena();
    const [first] = getArenaSnapshot().panels;
    rememberSetting(first.id, "temperature", 1.4);
    rememberSetting(first.id, "permission_mode", "never_ask");
    sendArena({ question: "q" });
    await settle();
    lastTurn().finish("one");
    await settle();
    lastTurn().finish("two");
    await settle();

    backend.calls.length = 0;
    newComparison();
    await settle();

    expect(before.some((id) => backend.conversations.has(id))).toBe(false);
    const created = backend.calls.filter((call) => call.method === "POST").map((call) => call.body);
    expect(created).toEqual([
      { llm_id: 1, ephemeral: true, temperature: 1.4, permission_mode: "never_ask" },
      { llm_id: 2, ephemeral: true },
    ]);
    expect(getArenaSnapshot().sentSeq).toBe(null);
  });

  it("forgets the creativity set before another model was picked, unless the change failed", async () => {
    await openArena();
    const [first, second] = getArenaSnapshot().panels;
    for (const { id } of [first, second]) rememberSetting(id, "temperature", 1.4);
    const saved = forgetSamplingFor(first.id, Promise.resolve({ llm_id: 2 }));
    // Set while the change is on its way: the user's again.
    rememberSetting(first.id, "top_p", 0.4);
    await saved;
    await forgetSamplingFor(second.id, Promise.resolve(null));
    backend.calls.length = 0;
    newComparison();
    await settle();
    const created = backend.calls.filter((call) => call.method === "POST").map((call) => call.body);
    expect(created).toEqual([
      { llm_id: 1, ephemeral: true, top_p: 0.4 },
      { llm_id: 2, ephemeral: true, temperature: 1.4 },
    ]);
  });

  it("drops the creativity set for a model deleted before a new comparison, and keeps the rest", async () => {
    await openArena();
    const [first] = getArenaSnapshot().panels;
    rememberSetting(first.id, "temperature", 1.4);
    rememberSetting(first.id, "web_search_enabled", true);
    initArena([MODELS[1]]);
    backend.calls.length = 0;
    newComparison();
    await settle();
    expect(backend.calls.find((call) => call.method === "POST").body).toEqual({
      llm_id: 2,
      ephemeral: true,
      web_search_enabled: true,
    });
  });

  it("opens a side again on the model an update replaced its own with, as the user set it", async () => {
    await openArena();
    const [first] = getArenaSnapshot().panels;
    rememberSetting(first.id, "temperature", 1.4);
    // Another model has the panel's place, which a model that is gone takes.
    initArena([MODELS[1], { id: 9, name: "alpha 2" }]);
    rememberSuccessor(MODELS[0], 9);
    backend.calls.length = 0;
    newComparison();
    await settle();
    expect(backend.calls.find((call) => call.method === "POST").body).toEqual({
      llm_id: 9,
      ephemeral: true,
      temperature: 1.4,
    });
  });

  it("forgets what another model's values replaced", async () => {
    await openArena();
    const [first] = getArenaSnapshot().panels;
    rememberSetting(first.id, "temperature", 1.4);
    rememberSetting(first.id, "reasoning_effort", "high");
    rememberSetting(first.id, "custom_prompt", "Be brief.");
    // The new model has an effort saved for it, and no instructions.
    rememberModel(first.id, {
      llm_id: 2,
      temperature: 0.7,
      reasoning_effort: "low",
      custom_prompt: "Be brief.",
    });
    backend.calls.length = 0;
    newComparison();
    await settle();
    expect(backend.calls.find((call) => call.method === "POST").body).toEqual({
      llm_id: 2,
      ephemeral: true,
      custom_prompt: "Be brief.",
    });
  });

  it("deletes every side when the window closes", async () => {
    await openArena();
    leaveArena();
    await settle();
    expect(backend.conversations.size).toBe(0);
  });
});

describe("a prompt", () => {
  it("goes to every side, one answer after the other, over several questions", async () => {
    const [a, b] = await openArena();
    sendArena({ question: "first" });
    await settle();
    // One model at a time: the other side waits for the slot.
    expect(backend.turns.map((turn) => turn.conversationId)).toEqual([a]);
    expect(getArenaStatus()).toBe("streaming");
    lastTurn().finish("A1");
    await settle();
    expect(backend.turns.map((turn) => turn.conversationId)).toEqual([a, b]);
    lastTurn().finish("B1");
    await settle();
    expect(getArenaStatus()).toBe("done-unseen");

    sendArena({ question: "second" });
    await settle();
    lastTurn().finish("A2");
    await settle();
    lastTurn().finish("B2");
    await settle();
    // The history of each side holds both exchanges.
    for (const [id, name] of [
      [a, "A"],
      [b, "B"],
    ]) {
      expect(backend.conversations.get(id).rows.map((row) => row.content)).toEqual([
        "first",
        `${name}1`,
        "second",
        `${name}2`,
      ]);
    }
  });

  it("asks for no title and names the Arena as the engine's holder", async () => {
    await openArena();
    sendArena({ question: "first" });
    await settle();
    expect(getSlotHolder().scope).toBe("arena");
    expect(backend.calls.some((call) => call.path.includes("generate_title"))).toBe(false);
  });

  it("carries its images and documents to every side", async () => {
    await openArena();
    sendArena({
      question: "",
      images: ["data:image/png;base64,AA=="],
      imagePaths: ["/tmp/a.png"],
      attachments: ["/tmp/notes.txt"],
    });
    await settle();
    lastTurn().finish("A");
    await settle();
    expect(backend.turns.map((turn) => turn.body)).toEqual(
      Array(2).fill(
        expect.objectContaining({
          images: ["data:image/png;base64,AA=="],
          image_paths: ["/tmp/a.png"],
          attachments: ["/tmp/notes.txt"],
        })
      )
    );
  });

  it("waits its turn between the conversations, in the order everything was sent", async () => {
    const [a, b] = await openArena();
    const { id } = await backend.post("/conversations/", { llm_id: 1 });
    const chat = String(id);
    sendArena({ question: "compare" });
    await settle();
    expect(send(chat, { question: "hello" })).toBe("queuedBehindArena");
    sendArena({ question: "again" });
    expect(getArenaSnapshot().notice.kind).toBe("arenaQueuedHere");
    for (let i = 0; i < 5; i += 1) {
      await settle();
      lastTurn().finish(`answer ${i}`);
    }
    await settle();
    expect(backend.turns.map((turn) => turn.conversationId)).toEqual([a, b, chat, a, b]);
  });

  it("says it waits behind a conversation that is answering", async () => {
    await openArena();
    const { id } = await backend.post("/conversations/", { llm_id: 1 });
    send(String(id), { question: "hello" });
    await settle();
    sendArena({ question: "compare" });
    expect(getArenaSnapshot().notice.kind).toBe("arenaQueuedBehind");
    expect(getArenaStatus()).toBe("queued");
  });
});

describe("a side waiting on a permission card", () => {
  it("does not hold the other, and answers in its place once decided", async () => {
    const [a, b] = await openArena();
    sendArena({ question: "search" });
    await settle();
    lastTurn().pause("ap-1", CALL);
    await settle();

    // The engine went to the other side while the card waits.
    expect(lastTurn().conversationId).toBe(b);
    expect(getArenaStatus()).toBe("approval");
    lastTurn().finish("B");
    await settle();
    expect(getSnapshot(a).pendingApproval.approval_id).toBe("ap-1");
    expect(getSnapshot(b).pendingApproval).toBe(null);
    expect(getArenaSnapshot()).toMatchObject({ running: false, waitingForApproval: true });

    answerApproval(a, { approvalId: "ap-1", answer: "allow_conversation" });
    await settle();
    // The answer concerns that side's conversation alone.
    expect(lastTurn()).toMatchObject({ conversationId: a, approvalId: "ap-1" });
    expect(lastTurn().body.decision).toBe("allow_conversation");
    lastTurn().finish("A");
    await settle();
    expect(getArenaSnapshot()).toMatchObject({ running: false, waitingForApproval: false });
  });

  it("goes with its card when a new comparison starts", async () => {
    const [a] = await openArena();
    sendArena({ question: "search" });
    await settle();
    lastTurn().pause("ap-1", CALL);
    await settle();
    lastTurn().finish("B");
    await settle();
    newComparison();
    await settle();
    expect(backend.conversations.has(a)).toBe(false);
    expect(getArenaSnapshot()).toMatchObject({ waitingForApproval: false, running: false });
    sendArena({ question: "again" });
    await settle();
    expect(lastTurn().conversationId).toBe(sides()[0]);
  });

  it("holds its own next question, not the other side's", async () => {
    const [a, b] = await openArena();
    sendArena({ question: "one" });
    sendArena({ question: "two" });
    await settle();
    lastTurn().pause("ap-1", CALL);
    await settle();
    lastTurn().finish("B1");
    await settle();
    expect(lastTurn()).toMatchObject({ conversationId: b, body: { question: "two" } });
    lastTurn().finish("B2");
    await settle();
    expect(backend.turnsOf(a)).toHaveLength(1);

    answerApproval(a, { approvalId: "ap-1", answer: "refuse" });
    await settle();
    lastTurn().finish("A1");
    await settle();
    expect(lastTurn()).toMatchObject({ conversationId: a, body: { question: "two" } });
  });
});

describe("Stop", () => {
  it("ends both sides: a question one side started stays on the other, interrupted", async () => {
    const [a, b] = await openArena();
    sendArena({ question: "running" });
    sendArena({ question: "waiting" });
    await settle();
    lastTurn().start();
    lastTurn().say("partial");
    await settle();
    // The other side holds the running prompt, which no click takes back.
    const waitingTurn = getSnapshot(b).queue[0].turnId;
    expect(getArenaSnapshot().keptTurns).toBe(waitingTurn);
    returnArenaPrompt(waitingTurn);
    expect(getSnapshot(b).queue).toHaveLength(2);

    stopArena();
    await settle();
    expect(backend.turnsOf(a)[0].signal.aborted).toBe(true);
    // The other side's question is written, then stopped at its first event.
    expect(lastTurn()).toMatchObject({ conversationId: b, body: { question: "running" } });
    lastTurn().start();
    await settle();
    expect(lastTurn().signal.aborted).toBe(true);
    // The prompt no side had started comes back, once.
    expect(restored()).toEqual(["waiting"]);
    expect(getArenaSnapshot().running).toBe(false);
    expect(getArenaStatus()).toBe("idle");
  });

  it("gives a waiting edit and the prompts behind it back in one piece, in order", async () => {
    const [a] = await openArena();
    sendArena({ question: "one" });
    await settle();
    lastTurn().finish("A1");
    await settle();
    lastTurn().start();
    await settle();
    edit(a, {
      editOfMessageId: backend.conversations.get(a).rows[0].id,
      question: "my long edit",
      baselineRowId: 99,
    });
    sendArena({ question: "two" });
    sendArena({ question: "three" });
    await settle();
    stopArena();
    await settle();
    expect(getSnapshot(a).queue).toHaveLength(0);
    expect(backend.turnsOf(a)).toHaveLength(1);
    expect(composerText()).toBe("my long edit\n\ntwo\n\nthree");
  });

  it("gives back a prompt stopped before anything and then refused by every side", async () => {
    const [a, b] = await openArena();
    let answer;
    const held = new Promise((resolve) => {
      answer = resolve;
    });
    client.fetch = async (url, options) => {
      if (!String(url).endsWith("/query")) return backend.fetch(url, options);
      await held;
      return { ok: false, status: 500, json: async () => ({}), text: async () => "" };
    };
    sendArena({ question: "lost" });
    await settle();
    stopArena();
    answer();
    await settle();
    expect(getSnapshot(a).live).toBe(null);
    expect(getSnapshot(b).queue).toHaveLength(0);
    expect(composerText()).toBe("lost");
  });

  it("refuses a waiting card", async () => {
    await openArena();
    sendArena({ question: "search" });
    await settle();
    lastTurn().pause("ap-1", CALL);
    await settle();
    lastTurn().finish("B");
    await settle();
    stopArena();
    await settle();
    expect(backend.calls.some((call) => call.path.endsWith("/approvals/ap-1/stop"))).toBe(true);
    expect(getArenaSnapshot().waitingForApproval).toBe(false);
  });
});

describe("prompts coming back into the composer", () => {
  it("returns a queued prompt once, from every side", async () => {
    const [a, b] = await openArena();
    sendArena({ question: "running" });
    sendArena({ question: "two" });
    sendArena({ question: "three" });
    await settle();
    returnArenaPrompt(getSnapshot(b).queue.find((item) => item.user.content === "two").turnId);
    await settle();
    expect(restored()).toEqual(["two"]);
    expect(returnLastArenaPrompt()).toBe(true);
    await settle();
    expect(restored()).toEqual(["three"]);
    expect(returnLastArenaPrompt()).toBe(false);
    expect(getSnapshot(a).queue).toHaveLength(0);
    expect(getSnapshot(b).queue.map((item) => item.user.content)).toEqual(["running"]);
  });

  it("takes the prompt being answered back from every side, with those behind it", async () => {
    const [a, b] = await openArena();
    sendArena({ question: "kept" });
    await settle();
    lastTurn().finish("A");
    await settle();
    lastTurn().finish("B");
    await settle();

    sendArena({ question: "mistake" });
    sendArena({ question: "next" });
    await settle();
    lastTurn().finish("A done");
    await settle();
    lastTurn().start();
    await settle();
    expect(lastTurn().conversationId).toBe(b);

    expect(await takeBackArena(getSnapshot(b).live.turnId)).toBe(true);
    await settle();
    expect(restored()).toEqual(["mistake\n\nnext"]);
    for (const id of [a, b]) {
      expect(backend.conversations.get(id).rows.map((row) => row.content)).toHaveLength(2);
      expect(getSnapshot(id)).toMatchObject({ live: null, queue: [] });
    }
  });
});

describe("a take-back", () => {
  it("keeps the text of an edit waiting on another side", async () => {
    const [a, b] = await openArena();
    sendArena({ question: "one" });
    await settle();
    lastTurn().finish("A1");
    await settle();
    lastTurn().start();
    await settle();
    edit(a, {
      editOfMessageId: backend.conversations.get(a).rows[0].id,
      question: "my long edit",
      baselineRowId: 99,
    });
    await settle();
    await takeBackArena(getSnapshot(b).live.turnId);
    await settle();
    expect(composerText()).toBe("one\n\nmy long edit");
  });

  it("says so when a side refused it", async () => {
    const [a, b] = await openArena();
    sendArena({ question: "one" });
    await settle();
    lastTurn().finish("A1");
    await settle();
    lastTurn().start();
    await settle();
    client.fetch = async (url, options) =>
      String(url).includes(`/conversations/${a}/turns/`)
        ? {
            ok: false,
            status: 409,
            json: async () => ({ error: { detail: { reason: "summarized_zone" } } }),
          }
        : backend.fetch(url, options);
    expect(await takeBackArena(getSnapshot(b).live.turnId)).toBe(false);
  });

  // The second prompt slips into A's answer at a tool step, stored under the
  // name of its queue row, then B answers both.
  const slipIntoTheFirstSide = async () => {
    const [a, b] = await openArena();
    sendArena({ question: "one" });
    sendArena({ question: "two" });
    sendArena({ question: "three" });
    await settle();
    const turn = lastTurn();
    turn.start();
    await settle();
    const { queueId } = getSnapshot(a).queue[0];
    const conversation = backend.conversations.get(a);
    conversation.rows = [
      ...conversation.rows,
      { id: 900, sender: "user", content: "two", client_turn_id: queueId, trace: null },
    ];
    turn.event({
      t: "user_injected",
      items: [{ queue_id: queueId, user_message_id: 900, content: "two", notices: [] }],
    });
    await settle();
    return { a, b, turn };
  };

  it("is not offered on a prompt mixed into another side's answer", async () => {
    const { a, b, turn } = await slipIntoTheFirstSide();
    turn.finish("A answers both");
    await settle();
    // The first prompt leaves with what slipped into its answer.
    expect(getArenaSnapshot().keptTurns).not.toContain(getSnapshot(b).live.turnId);
    lastTurn().finish("B1");
    await settle();
    const { turnId } = getSnapshot(b).live;
    lastTurn().start();
    await settle();
    expect(getArenaSnapshot().keptTurns).toContain(turnId);
    await takeBackArena(turnId);
    await settle();
    expect(restored()).toEqual([]);
    expect(getSnapshot(b).live.turnId).toBe(turnId);
    expect(backend.conversations.get(a).rows.map((row) => row.content)).toEqual([
      "one",
      "two",
      "A answers both",
    ]);
  });

  it("counts the answer a prompt slipped into as that side's answer to it", async () => {
    const { turn } = await slipIntoTheFirstSide();
    turn.refuse("[ERROR_MESSAGE_SYSTEM] boom");
    await settle();
    lastTurn().finish("B1");
    await settle();
    lastTurn().refuse("[ERROR_MESSAGE_SYSTEM] boom");
    await settle();
    // Both sides failed on "two": the prompt behind it comes back.
    expect(composerText()).toBe("three");
  });
});

describe("failures", () => {
  it("counts the sides still there: a prompt the last of them lost comes back", async () => {
    const [, b] = await openArena();
    sendArena({ question: "one" });
    sendArena({ question: "two" });
    await settle();
    lastTurn().pause("ap-1", CALL);
    await settle();
    backend.state.refuseTurns = new Set([b]);
    lastTurn().finish("B1");
    await settle();
    expect(composerText()).toBe("");
    removePanel(getArenaSnapshot().panels[0].id);
    await settle();
    expect(composerText()).toBe("two");
  });

  it("never touches the conversations' queues, the engine's failure included", async () => {
    const [a, b] = await openArena();
    const { id } = await backend.post("/conversations/", { llm_id: 1 });
    sendArena({ question: "compare" });
    await settle();
    send(String(id), { question: "hello" });
    const fail = (turn) => {
      turn.start();
      turn.event({
        t: "error",
        text: "[ERROR_MESSAGE_SYSTEM] x",
        code: "CUDA_DRIVER_TOO_OLD",
        raw: "r",
      });
      turn.done(turn.store("[ERROR_MESSAGE_SYSTEM] x"));
    };
    fail(lastTurn());
    await settle();
    expect(getSnapshot(String(id)).queue).toHaveLength(1);
    fail(lastTurn());
    await settle();
    expect(lastTurn().conversationId).toBe(String(id));
    // One dialog for the two sides, and closing it closes both.
    expect(getArenaSnapshot().engineFailure.code).toBe("CUDA_DRIVER_TOO_OLD");
    dismissEngineFailure();
    expect(getArenaSnapshot().engineFailure).toBe(null);
    expect([a, b].map((side) => getSnapshot(side).engineFailure)).toEqual([null, null]);
  });

  it("is not touched by a conversation's engine failure", async () => {
    const [a, b] = await openArena();
    const { id } = await backend.post("/conversations/", { llm_id: 1 });
    send(String(id), { question: "hello" });
    await settle();
    sendArena({ question: "compare" });
    lastTurn().start();
    lastTurn().event({
      t: "error",
      text: "[ERROR_MESSAGE_SYSTEM] x",
      code: "CUDA_DRIVER_TOO_OLD",
      raw: "r",
    });
    lastTurn().done(null);
    await settle();
    expect(restored()).toEqual([]);
    expect(lastTurn()).toMatchObject({ conversationId: a, body: { question: "compare" } });
    expect(getSnapshot(b).queue).toHaveLength(1);
  });

  it("goes on when one side fails, and stops the queue when they all do", async () => {
    const [a, b] = await openArena();
    sendArena({ question: "one" });
    sendArena({ question: "two" });
    sendArena({ question: "three" });
    await settle();
    lastTurn().refuse("[ERROR_MESSAGE_SYSTEM] boom");
    await settle();
    expect(lastTurn()).toMatchObject({ conversationId: b, body: { question: "one" } });
    lastTurn().finish("B1");
    await settle();
    expect(lastTurn()).toMatchObject({ conversationId: a, body: { question: "two" } });
    lastTurn().refuse("[ERROR_MESSAGE_SYSTEM] boom");
    await settle();
    lastTurn().refuse("[ERROR_MESSAGE_SYSTEM] boom");
    await settle();
    expect(restored()).toEqual(["three"]);
    expect(backend.turns).toHaveLength(4);
    expect(getArenaStatus()).toBe("error-unseen");
  });

  it("gives back a prompt the backend wrote on no side", async () => {
    const [a, b] = await openArena();
    backend.state.refuseTurns = new Set([a, b]);
    sendArena({ question: "lost" });
    await settle();
    expect(restored()).toEqual(["lost"]);
  });

  it("keeps in its panel the failure of a side alone", async () => {
    const [a] = await openArena();
    backend.state.refuseTurns = new Set([a]);
    sendArena({ question: "half" });
    await settle();
    lastTurn().finish("B");
    await settle();
    expect(restored()).toEqual([]);
    expect(getSnapshot(a).settled.assistant.content).toContain("[ERROR_MESSAGE_SYSTEM]");
  });
});

describe("the Arena out of sight", () => {
  const compare = async () => {
    sendArena({ question: "q" });
    await settle();
    lastTurn().finish("A");
    await settle();
    lastTurn().finish("B");
    await settle();
  };

  it("announces once, when nothing is left to answer, and is seen when shown", async () => {
    await openArena();
    const ends = vi.fn();
    onArenaEnded(ends);
    await compare();
    expect(ends).toHaveBeenCalledTimes(1);
    expect(ends).toHaveBeenCalledWith({
      outcome: "answered",
      answers: [
        { content: "A", failed: false },
        { content: "B", failed: false },
      ],
    });
    expect(getArenaStatus()).toBe("done-unseen");
    setArenaViewing(true);
    expect(getArenaStatus()).toBe("idle");
  });

  it("announces a waiting card at once", async () => {
    await openArena();
    const ends = vi.fn();
    onArenaEnded(ends);
    sendArena({ question: "q" });
    await settle();
    lastTurn().pause("ap-1", CALL);
    await settle();
    expect(ends).toHaveBeenCalledWith({ outcome: "approval", answers: [] });
  });

  it("never shows a side as a conversation: no status, no badge, no notification", async () => {
    const [a, b] = await openArena();
    const chatEnds = vi.fn();
    onTurnEnded(chatEnds);
    const source = createConversationAttentionSource();
    const announced = vi.fn();
    source.onAnswerEnded(announced);
    sendArena({ question: "q" });
    await settle();
    expect(getStatuses().has(a)).toBe(false);
    lastTurn().finish("A");
    await settle();
    lastTurn().pause("ap-1", CALL);
    await settle();
    expect([...getStatuses().keys()]).toEqual([]);
    expect(getStatuses().has(b)).toBe(false);
    expect(source.unseenKeys()).toEqual([]);
    expect(chatEnds).not.toHaveBeenCalled();
    expect(announced).not.toHaveBeenCalled();
  });
});

describe("a backend restarted under the window", () => {
  it("starts the sides over and gives the waiting prompts back", async () => {
    const before = await openArena();
    sendArena({ question: "running" });
    sendArena({ question: "waiting" });
    await settle();
    lastTurn().start();
    await settle();
    holdForBackendRestart();
    lastTurn().cut();
    await settle();
    backend.restart();

    reopenArenaAfterRestart();
    resumeAfterBackendRestart();
    await settle();

    expect(sides().every((id) => id && !before.includes(id))).toBe(true);
    expect(getArenaSnapshot()).toMatchObject({ cleared: true, running: false, sentSeq: null });
    expect(restored()).toEqual(["waiting"]);
    // Nothing went to the conversations that are gone.
    expect(backend.turns).toHaveLength(1);
  });
});
