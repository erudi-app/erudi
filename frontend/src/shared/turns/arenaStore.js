// The Arena store: a comparison belongs to the app, not to the page that
// shows it. Each panel is one side of the comparison, and each side is an
// ephemeral conversation of its own (its rows, its thread, its settings, its
// permission cards and its work folder), answered by the conversations' turn
// store (turnStore.js) like any other. This store holds what belongs to the
// Arena alone: which conversation each panel shows, the prompts sent to every
// side, the Arena's status, and what its Stop, its take-back and a failure do
// to all the sides.
//
// The order of the answers is the turn store's: each side's turn asks for the
// engine slot, first come first served, across the sides and the
// conversations, so two local models answer one after the other. A side that
// waits on a permission card holds no slot: the next side answers. A side on a
// cloud model waits for nobody.
//
// The sides last as long as the session: leaving the page keeps them, a new
// comparison or a removed panel deletes them, and a window that closes or
// reloads deletes them too (EphemeralConversationGuard); the backend deletes
// what a crash left. They are never listed (docs/guides/conversations.md).
import { API_BASE_URL } from "../../config/api.js";
import { tracedFetch } from "../../services/api/client";
import { ARENA_DRAFT_KEY, composerContentOf, queueRestore } from "../composerDrafts";
import { installedModel } from "../modelSuccessors";
import { leaveConversation, markEphemeral } from "../../utils/ephemeralConversations";
import { withoutPastedImageFiles } from "../../utils/pastedImagePaths";
import { hasMissingWeights, offeredModels } from "../../utils/modelWeights";
import { createLogger } from "../../utils/logger";
import { noteConversation, runsInCloud } from "./cloudConversations";
import { getSlotHolder } from "./engineSlot";
import {
  cancelQueuedRewrite,
  claimForArena,
  clearEngineFailure,
  discardQueued,
  dropConversation,
  getSnapshot as getTurnSnapshot,
  newTurnId,
  onTurnEnded,
  retract,
  send,
  stop,
  stopApproval,
  stopWhenStarted,
  subscribe as subscribeTurns,
  takeBackLast,
  withdrawQueued,
} from "./turnStore";

const log = createLogger("arenaStore");

export const MAX_PANELS = 4;
const INITIAL_PANELS = 2;

// The values a new model replaces with its own, whatever the user had set.
const SAMPLING_FIELDS = ["temperature", "top_p"];

// ---------------------------------------------------------------------------
// State. Every value the snapshot exposes is replaced, never mutated.

let models = [];
// `{id, llmId, conversationId, openFailed}`: `conversationId` null while the
// side's conversation is being created, or when no model is installed.
let panels = [];
let nextPanelId = 0;
// What the user set on each panel, by panel id, as `{field: value}`
// (`rememberSetting`): what its next conversation is created with. Every other
// value is left to the backend, which resolves it as for any new conversation
// (the model's saved value, else the global setting).
const chosenOf = new Map();
// The prompts of the comparison, in the order they were sent:
// `{seq, started, slipped, returned, settled, content,
// turns: Map(conversationId -> turnId), outcomes: Map(conversationId ->
// outcome)}`. The turn store shares each one as the `ticket` of its sends, and
// writes `started` and `slipped` (the sides where it slipped into the answer
// to an earlier prompt).
let prompts = [];
let nextSeq = 0;
// What comes back into the composer, one after the other in the order it was
// taken out (`giveBack`).
let handBacks = Promise.resolve();
// The answers of the latest prompt (or regenerated answer), in the order they
// ended, until the Arena has nothing left to answer.
let round = { of: null, answers: [] };
// The outcome of answers that ended out of sight: "done" or "error" until the
// Arena is shown again.
let unseen = null;
let viewing = false;
// The latest word about a prompt that did not start at once (QueueNotice).
let notice = null;
let noticeSeq = 0;
// The backend restarted under the window and took the comparison with it.
let cleared = false;

const listeners = new Set();
// Who hears that the Arena finished answering (shared/attention).
const endListeners = new Set();
let snapshot = null;

const sideOf = (panel) => (panel.conversationId ? getTurnSnapshot(panel.conversationId) : null);
const isLive = (side) => Boolean(side?.live);
// Messages held behind a permission card wait for the user, not for a turn.
const isQueued = (side) => Boolean(side && side.queue.length > 0 && !side.pendingApproval);
const isPaused = (side) => Boolean(side?.pendingApproval && !side.deciding);
const isAnswering = (side) => isLive(side) || isQueued(side) || Boolean(side?.deciding);

function buildSnapshot() {
  const sides = panels.map(sideOf);
  const running = sides.some(isAnswering);
  const waitingForApproval = sides.some(isPaused);
  let status = "idle";
  if (waitingForApproval) {
    status = "approval";
  } else if (sides.some(isLive)) {
    status = "streaming";
  } else if (running) {
    status = "queued";
  } else if (unseen) {
    status = `${unseen}-unseen`;
  }
  return {
    models,
    panels,
    // An answer is being written, or a prompt waits its turn, on some side.
    running,
    // Some side waits for the user's answer to a permission card.
    waitingForApproval,
    // The number of the last prompt sent, null before the first.
    sentSeq: prompts.at(-1)?.seq ?? null,
    // The turns no click takes back into the composer.
    keptTurns: keptTurns(sides),
    // The failure of a side the app can act on, one at a time: two sides
    // that failed for the same reason show one dialog.
    engineFailure: sides.map((side) => side?.engineFailure).find(Boolean) ?? null,
    notice,
    cleared,
    status,
  };
}

const NO_TURNS = "";

const inArena = (conversationId) => panels.some((panel) => panel.conversationId === conversationId);

// A prompt that slipped into a side's answer to an earlier one is part of that
// answer: it cannot leave every side any more, and Stop is its way out.
const isMixedIn = (prompt) => [...prompt.slipped].some(inArena);

// A turn waiting on its side while another side answers its prompt, and the
// turn of a prompt mixed into another side's earlier answer. As one string of
// turn ids: compared by value, so the snapshot keeps its identity while a side
// streams.
function keptTurns(sides) {
  const waiting = new Set(sides.flatMap((side) => side?.queue.map((item) => item.turnId) ?? []));
  const live = new Set(sides.map((side) => side?.live?.turnId));
  const ids = prompts
    .filter((prompt) => prompt.started)
    .flatMap((prompt) =>
      [...prompt.turns.values()].filter(
        (turnId) => waiting.has(turnId) || (isMixedIn(prompt) && live.has(turnId))
      )
    );
  return ids.length > 0 ? ids.join(" ") : NO_TURNS;
}

function publish() {
  const next = buildSnapshot();
  if (snapshot && Object.keys(next).every((key) => Object.is(next[key], snapshot[key]))) {
    return;
  }
  snapshot = Object.freeze(next);
  listeners.forEach((listener) => listener());
}

const findPanel = (panelId) => panels.find((panel) => panel.id === panelId);
const changePanel = (panelId, change) => {
  panels = panels.map((panel) => (panel.id === panelId ? { ...panel, ...change } : panel));
};

// ---------------------------------------------------------------------------
// The sides: one ephemeral conversation per panel

// A cloud model takes a side by itself only when there is none here: the
// questions would leave the computer without having been sent there (#901).
const modelAt = (index) => {
  const offered = offeredModels(models);
  const here = offered.filter((model) => !model.provider);
  const pool = here.length > 0 ? here : offered;
  return pool.length > 0 ? pool[index % pool.length] : null;
};

// Creates the panel's conversation on its model, on the one an update replaced
// it with, or on the one at its place when its own is gone (whose creativity and
// diversity then apply). A panel
// removed or opened again meanwhile has no use for the conversation that comes
// back: it is deleted.
async function openSide(panelId) {
  const { llmId: own } = findPanel(panelId);
  const installed = installedModel(models, own);
  const model = installed && !hasMissingWeights(installed) ? installed : replacementModel(panelId);
  if (model && own !== null && model !== installed) {
    forget(panelId, (field) => SAMPLING_FIELDS.includes(field));
  }
  const llmId = model?.id ?? null;
  const opening = {};
  changePanel(panelId, { llmId, conversationId: null, openFailed: false, opening });
  publish();
  if (llmId === null) {
    return;
  }
  const current = () => findPanel(panelId)?.opening === opening;
  try {
    const res = await tracedFetch(`${API_BASE_URL}/conversations/`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...chosenOf.get(panelId),
        llm_id: llmId,
        ephemeral: true,
      }),
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const conversation = await res.json();
    noteConversation(conversation);
    const conversationId = String(conversation.id);
    markEphemeral(conversationId);
    if (!current()) {
      leaveConversation(conversationId);
      return;
    }
    claimForArena(conversationId, ARENA_DRAFT_KEY);
    changePanel(panelId, { conversationId });
  } catch (error) {
    if (!current()) {
      return;
    }
    log.error(`The conversation of Arena panel ${panelId} could not be created`, error);
    changePanel(panelId, { openFailed: true });
  }
  publish();
}

const makePanel = () => {
  const panel = {
    id: nextPanelId,
    llmId: null,
    conversationId: null,
    openFailed: false,
    opening: null,
  };
  nextPanelId += 1;
  return panel;
};

/**
 * The page read the local models. The first time, the two first panels open on
 * the first two models. A panel opened while none was installed takes the
 * model at its place; one whose model is gone keeps its conversation, which
 * the panel moves to another model.
 */
export function initArena(localModels) {
  models = Array.isArray(localModels) ? localModels : [];
  if (panels.length === 0) {
    panels = Array.from({ length: INITIAL_PANELS }, makePanel);
    panels.forEach((panel) => openSide(panel.id));
  } else {
    panels.filter((panel) => panel.llmId === null).forEach((panel) => openSide(panel.id));
  }
  publish();
}

/** The model a panel takes when its own is no longer installed, or null. */
export function replacementModel(panelId) {
  return modelAt(panels.findIndex((panel) => panel.id === panelId));
}

/** Adds a panel (up to MAX_PANELS) on the next model; returns its id. */
export function addPanel() {
  if (panels.length >= MAX_PANELS) {
    return null;
  }
  const panel = makePanel();
  panels = [...panels, panel];
  openSide(panel.id);
  publish();
  return panel.id;
}

/** Removes a panel and its conversation, never the last one. */
export function removePanel(panelId) {
  const panel = findPanel(panelId);
  if (!panel || panels.length <= 1) {
    return;
  }
  panels = panels.filter((other) => other !== panel);
  chosenOf.delete(panelId);
  if (panel.conversationId) {
    leaveConversation(panel.conversationId);
  }
  // The prompts it had not answered are now the other sides' alone.
  prompts.forEach(settlePrompt);
  publish();
}

/** Creates the panel's conversation again after a failure. */
export function reopenPanel(panelId) {
  if (findPanel(panelId)?.openFailed) {
    openSide(panelId);
  }
}

const forget = (panelId, isGone) =>
  chosenOf.set(
    panelId,
    Object.fromEntries(
      Object.entries(chosenOf.get(panelId) ?? {}).filter(([field]) => !isGone(field))
    )
  );

/** The user set `field` (an API name of the conversation's creation) on a panel. */
export function rememberSetting(panelId, field, value) {
  if (findPanel(panelId)) {
    chosenOf.set(panelId, { ...chosenOf.get(panelId), [field]: value });
  }
}

/**
 * The user picked another model for a panel: it brings its own creativity and
 * diversity, and one set after the pick is the user's again. `changing` resolves
 * null when the change could not be saved: what was set before it stands.
 */
export async function forgetSamplingFor(panelId, changing) {
  const { temperature, top_p: topP } = chosenOf.get(panelId) ?? {};
  forget(panelId, (field) => SAMPLING_FIELDS.includes(field));
  const changed = await changing;
  if (!changed && findPanel(panelId)) {
    const before = Object.entries({ temperature, top_p: topP }).filter(
      ([, value]) => value !== undefined
    );
    chosenOf.set(panelId, { ...Object.fromEntries(before), ...chosenOf.get(panelId) });
  }
  return changed;
}

/**
 * The model a panel's conversation has now, with its `values`: what the user
 * had set and the new model's saved values replaced is no longer theirs.
 *
 * A model update that moved the conversation comes here too, and not through
 * `forgetSamplingFor`: the user picked no other model, so the creativity and
 * diversity they set stay theirs, as the backend leaves them on the
 * conversation. Only a value it replaced goes.
 */
export function rememberModel(panelId, { llm_id: llmId, ...values }) {
  const panel = findPanel(panelId);
  if (!panel || llmId === null || llmId === panel.llmId) {
    return;
  }
  forgetReplaced(panelId, values);
  changePanel(panelId, { llmId });
  publish();
}

/**
 * What the user set on a panel and its conversation does not hold (its save
 * failed, another model's values replaced it) is not kept for the next one.
 */
export function forgetReplaced(panelId, values) {
  const chosen = chosenOf.get(panelId) ?? {};
  forget(panelId, (field) => Object.hasOwn(values, field) && values[field] !== chosen[field]);
}

const startOver = () => {
  prompts = [];
  round = { of: null, answers: [] };
  unseen = null;
  notice = null;
};

/**
 * A new comparison: every side starts over on its model with what the user set
 * on it, and the conversations of the previous one are deleted.
 */
export function newComparison() {
  const left = panels.map((panel) => panel.conversationId).filter(Boolean);
  startOver();
  cleared = false;
  panels.forEach((panel) => openSide(panel.id));
  left.forEach((conversationId) => leaveConversation(conversationId));
  publish();
}

/**
 * The window closes or reloads: the sides' conversations are deleted by
 * requests that outlive it.
 */
export function leaveArena() {
  panels.forEach((panel) => {
    if (panel.conversationId) {
      leaveConversation(panel.conversationId, { keepalive: true });
    }
  });
}

/**
 * A backend started under a window that stayed open (the inference-engine
 * switch, a crash): it deleted the sides' conversations with the other
 * ephemeral ones, so the sides start over, and the prompts no side had started
 * come back into the composer. Called before the queued messages go on.
 */
export function reopenArenaAfterRestart() {
  if (!panels.some((panel) => panel.conversationId)) {
    return;
  }
  const waiting = prompts.filter((prompt) => !prompt.started && !prompt.returned);
  if (waiting.length > 0) {
    queueRestore(ARENA_DRAFT_KEY, composerContentOf(waiting.map((prompt) => prompt.content)));
  }
  cleared = prompts.length > 0;
  startOver();
  panels.forEach((panel) => {
    if (panel.conversationId) {
      dropConversation(panel.conversationId);
    }
    openSide(panel.id);
  });
  publish();
}

// ---------------------------------------------------------------------------
// The prompts

const sayWaiting = (kind) => {
  noticeSeq += 1;
  notice = { kind, at: Date.now(), seq: noticeSeq };
};

/**
 * Sends a prompt to every side. Each one answers it in its turn, by itself,
 * page shown or not.
 */
export function sendArena({ question = "", images = [], imagePaths = [], attachments = [] } = {}) {
  if (!question.trim() && images.length === 0 && attachments.length === 0) {
    return;
  }
  if (panels.some((panel) => !panel.conversationId)) {
    return;
  }
  if (panels.some((panel) => isAnswering(sideOf(panel)))) {
    sayWaiting("arenaQueuedHere");
  } else if (
    getSlotHolder()?.scope === "chat" &&
    !panels.every((panel) => runsInCloud(panel.conversationId))
  ) {
    sayWaiting("arenaQueuedBehind");
  }
  cleared = false;
  const content = { question, images, imagePaths, attachments };
  const prompt = {
    seq: nextSeq,
    started: false,
    slipped: new Set(),
    returned: false,
    settled: false,
    content,
    turns: new Map(panels.map((panel) => [panel.conversationId, newTurnId()])),
    outcomes: new Map(),
  };
  nextSeq += 1;
  prompts = [...prompts, prompt];
  prompt.turns.forEach((turnId, conversationId) =>
    send(conversationId, { ...content, turnId, ticket: prompt })
  );
  publish();
}

const promptOfTurn = (turnId) =>
  prompts.find((prompt) => [...prompt.turns.values()].includes(turnId));

const waitingPrompts = () => prompts.filter((prompt) => !prompt.started && !prompt.returned);

// Restores what `contents` resolves to (composer items) in one piece, after
// whatever was taken out before it.
function giveBack(contents) {
  handBacks = handBacks
    .then(() => contents)
    .then((items) => {
      if (items.length > 0) {
        queueRestore(ARENA_DRAFT_KEY, composerContentOf(items));
      }
    })
    .catch((error) => log.error("The Arena's prompts could not be given back", error));
}

// Prompts no side has started leave every side and come back once, in the
// order they were sent, after `lead` (what comes back with them). One that
// slipped into an answer meanwhile on every side stays there.
function returnPrompts(returning, lead = []) {
  if (returning.length + lead.length === 0) {
    return;
  }
  returning.forEach((prompt) => {
    prompt.returned = true;
  });
  const decisions = returning.map((prompt) =>
    Promise.all([...prompt.turns].map(([id, turnId]) => withdrawQueued(id, turnId)))
  );
  giveBack(
    Promise.all(decisions).then((sides) => [
      ...lead,
      ...returning.filter((_, i) => sides[i].includes(true)).map((prompt) => prompt.content),
    ])
  );
}

// The edits waiting their turn, on every side: cancelled, their text comes back.
const cancelEdits = () =>
  panels.flatMap((panel) =>
    panel.conversationId ? cancelQueuedRewrite(panel.conversationId) : []
  );

/** A queued prompt clicked: it leaves every side and comes back into the composer. */
export function returnArenaPrompt(turnId) {
  const prompt = promptOfTurn(turnId);
  if (prompt && !prompt.started && !prompt.returned) {
    returnPrompts([prompt]);
  }
}

/** Arrow Up in the empty composer: the last queued prompt. False when none waits. */
export function returnLastArenaPrompt() {
  const last = waitingPrompts().slice(-1);
  returnPrompts(last);
  return last.length > 0;
}

/**
 * Stop: every side ends, keeping what it wrote (a card waiting is refused). A
 * prompt another side has started stays in the thread of the sides that had
 * not, with an interrupted answer to regenerate; the edits that waited and the
 * prompts no side had started come back into the composer.
 */
export function stopArena() {
  round = { of: null, answers: [] };
  returnPrompts(waitingPrompts(), cancelEdits());
  panels.forEach((panel) => {
    const { conversationId } = panel;
    const side = sideOf(panel);
    if (!side) {
      return;
    }
    side.queue.forEach((item) => stopWhenStarted(conversationId, item.turnId));
    if (side.live) {
      stop(conversationId);
    } else if (side.pendingApproval) {
      stopApproval(conversationId);
    }
  });
}

/**
 * Takes back the prompt whose answer a side is writing (`turnId`): it leaves
 * every side, answered or not, and comes back into the composer followed by
 * the edits that waited and the prompts sent after it. Resolves whether every
 * side confirmed. A prompt mixed into another side's earlier answer is not
 * taken back (`keptTurns`).
 */
export async function takeBackArena(turnId) {
  const prompt = promptOfTurn(turnId);
  if (!prompt || prompt.returned || isMixedIn(prompt)) {
    return true;
  }
  const taken = prompts.filter((other) => other.seq >= prompt.seq && !other.returned);
  taken.forEach((other) => {
    other.returned = true;
  });
  prompts = prompts.filter((other) => !taken.includes(other));
  round = { of: null, answers: [] };
  const [first, ...behind] = taken.map(({ content }) => content);
  const contents = [first, ...cancelEdits(), ...behind];
  const results = await Promise.all(
    [...prompt.turns]
      .filter(([conversationId]) => inArena(conversationId))
      .map(async ([conversationId, sideTurnId]) => {
        const side = getTurnSnapshot(conversationId);
        const waiting = side.queue.some((item) => item.turnId === sideTurnId);
        discardQueued(conversationId);
        if (waiting) {
          return null;
        }
        return side.live?.turnId === sideTurnId
          ? retract(conversationId, sideTurnId)
          : takeBackLast(conversationId, { clientTurnId: sideTurnId });
      })
  );
  // The backend deleted the pasted images' files with the exchange: the
  // composer saves them again from their bytes.
  const removed = results.some((result) => result?.removed);
  queueRestore(
    ARENA_DRAFT_KEY,
    composerContentOf(removed ? contents.map(withoutPastedImageFiles) : contents)
  );
  publish();
  return !results.some((result) => result?.failed || result?.refused);
}

// ---------------------------------------------------------------------------
// The ends of the sides' answers

const isSeen = () => viewing && !(typeof document !== "undefined" && document.hidden);

// A prompt every side has ended on. As in a conversation, a failure stops the
// queue, once it is every side's: the prompts behind come back, after the
// prompt itself when no backend wrote its question.
function settlePrompt(prompt) {
  const outcomes = [...prompt.turns.keys()].filter(inArena).map((id) => prompt.outcomes.get(id));
  if (prompt.settled || prompt.returned || outcomes.length === 0 || outcomes.includes(undefined)) {
    return;
  }
  prompt.settled = true;
  if (outcomes.includes("answered")) {
    return;
  }
  const lost = outcomes.every((outcome) => outcome === "lost");
  prompt.returned = lost;
  returnPrompts(waitingPrompts(), lost ? [prompt.content] : []);
}

function onSideEnded({ id, outcome, content, ticket, lost, stopped = false }) {
  if (!inArena(id)) {
    return;
  }
  if (stopped) {
    ticket?.outcomes.set(id, "lost");
    prompts.forEach(settlePrompt);
    return;
  }
  if (outcome === "approval") {
    // The user is asked for now, whatever the other sides do.
    announceEnd({ outcome, answers: [] });
    return;
  }
  const failed = outcome === "failed";
  const of = ticket ?? id;
  if (round.of !== of) {
    round = { of, answers: [] };
  }
  round.answers.push({ content, failed });
  ticket?.outcomes.set(id, lost ? "lost" : outcome);
  // The prompts that slipped into this answer end with it.
  prompts
    .filter((prompt) => prompt.slipped.has(id) && !prompt.outcomes.has(id))
    .forEach((prompt) => prompt.outcomes.set(id, outcome));
  prompts.forEach(settlePrompt);
  if (failed && !ticket) {
    // A regenerated or edited answer, its panel's alone.
    returnPrompts(waitingPrompts());
  }
  if (panels.some((panel) => isAnswering(sideOf(panel)))) {
    return;
  }
  const { answers } = round;
  round = { of: null, answers: [] };
  const allFailed = answers.every((answer) => answer.failed);
  if (!isSeen()) {
    unseen = allFailed ? "error" : "done";
  }
  publish();
  announceEnd({ outcome: allFailed ? "failed" : "answered", answers });
}

function announceEnd(event) {
  endListeners.forEach((listener) => {
    try {
      listener(event);
    } catch (error) {
      // A listener's defect must not keep the answer from ending: recorded
      // here, where it is caught.
      log.error("An Arena-ended listener failed", error);
    }
  });
}

/**
 * Whether the Arena page is shown: what decides answers end seen, and what
 * clears the unseen state.
 */
export function setArenaViewing(shown) {
  viewing = Boolean(shown);
  if (unseen && isSeen()) {
    unseen = null;
    publish();
  }
}

// Answers that ended while the window was hidden are seen the moment the
// window comes back to the Arena.
if (typeof window !== "undefined") {
  const clearUnseenOnReturn = () => {
    if (viewing) {
      setArenaViewing(true);
    }
  };
  window.addEventListener("focus", clearUnseenOnReturn);
  if (typeof document !== "undefined") {
    document.addEventListener("visibilitychange", clearUnseenOnReturn);
  }
}

/** The dialog of an engine failure was closed: for every side that failed so. */
export function dismissEngineFailure() {
  const { code } = snapshot.engineFailure ?? {};
  panels.map(sideOf).forEach((side, i) => {
    if (side?.engineFailure && side.engineFailure.code === code) {
      clearEngineFailure(panels[i].conversationId);
    }
  });
}

/** The note that a restart cleared the comparison was read. */
export function dismissCleared() {
  cleared = false;
  publish();
}

/** Whether the Arena page is shown now. */
export function arenaViewed() {
  return viewing;
}

/**
 * Hears the Arena's answers end on their own, never ones the user stopped or
 * took back: `{outcome, answers: [{content, failed}]}`. "approval" as soon as
 * a side pauses on a permission card; "answered" or "failed" (every side of
 * the latest prompt failed) once nothing is left to answer, with the latest
 * prompt's answers in the order they ended. Returns the unsubscribe function.
 */
export function onArenaEnded(listener) {
  endListeners.add(listener);
  return () => endListeners.delete(listener);
}

export function subscribeArena(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** The immutable snapshot (stable between changes, never one per token). */
export function getArenaSnapshot() {
  return snapshot;
}

/**
 * The Arena's status, in the conversations' vocabulary: "approval",
 * "streaming", "queued", "done-unseen", "error-unseen" or "idle". What the
 * sidebar shows.
 */
export function getArenaStatus() {
  return snapshot.status;
}

/** Test helper: forget the panels and their conversations (nothing is sent). */
export function resetArenaStore() {
  panels.forEach((panel) => panel.conversationId && dropConversation(panel.conversationId));
  models = [];
  panels = [];
  nextPanelId = 0;
  chosenOf.clear();
  handBacks = Promise.resolve();
  startOver();
  viewing = false;
  cleared = false;
  endListeners.clear();
  onTurnEnded(onSideEnded, { scope: "arena" });
  publish();
}

onTurnEnded(onSideEnded, { scope: "arena" });
subscribeTurns(publish);
publish();
