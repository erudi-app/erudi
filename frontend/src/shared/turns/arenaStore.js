// The Arena store: a comparison belongs to the app, not to the page that
// shows it. A session singleton like the conversations' turn store
// (turnStore.js), holding the panels (model, sampling, custom prompt, the
// messages of this session), the comparison running, the Arena's own queue and
// its status. The page subscribes through useArena; leaving it keeps the
// comparison running, and a queued prompt dispatches with no page at all. A
// reload or a restart loses everything, as the Arena keeps no history (the
// backend is stateless: one POST per panel, nothing persisted).
//
// One job holds the engine slot (scope "arena") at a time: a comparison (the
// prompt on every panel, the panels' requests in parallel as before, the
// backend serializing them) or one panel's regenerated answer. The slot is
// requested when the prompt is sent, so a conversation's message and an Arena
// prompt are answered in the order they were sent. The Arena's queue is its
// own: a prompt sent while a comparison runs never mixes with a conversation's
// queue.
import apiClient from "../../services/api/client";
import { askArena } from "../../services/arenaService";
import { ARENA_DRAFT_KEY, queueRestore } from "../composerDrafts";
import { successorIn } from "../modelSuccessors";
import i18n from "../../i18n";
import { createLogger } from "../../utils/logger";
import { baseName } from "../../utils/messageContent";
import { defaultsFor } from "../../utils/samplingDefaults";
import { requestSlot } from "./engineSlot";
import { makeCoalescer } from "./turnStore";

const log = createLogger("arenaStore");

export const MAX_PANELS = 4;
const INITIAL_PANELS = 2;

// A slider the user moved is sent; an untouched one is left to the backend,
// which applies the panel model's saved or recommended value (#609).
const UNTOUCHED = Object.freeze({ temperature: false, topP: false });

// A slider shows the model's value unless the user moved it.
const seeded = (entry, current, touched) =>
  touched || typeof entry?.value !== "number" ? current : entry.value;

// ---------------------------------------------------------------------------
// State. Every value the snapshot exposes is replaced, never mutated, so a
// panel that did not change keeps its identity across publications.

let models = [];
let panels = [];
let nextPanelId = 0;
let nextKey = 0;
// Queued jobs, in the order they were sent: { id, prompt, panelId, cancelled }
// — `panelId` null for a comparison, a panel's id for its regenerated answer.
let queue = [];
// The job holding the slot: { item, controller, targets: [{ panelId, userKey,
// answerKey }] }, or null.
let job = null;
// The outcome of a job that ended out of sight: "done" or "error" until the
// Arena is shown again. It changes only then (cleared) or when a newer job
// ends out of sight with an outcome of its own (replaced): a job the user
// stopped has none and leaves it as it is.
let unseen = null;
let viewing = false;
// The latest defaults request per panel: an answer for a model the panel has
// since left is ignored.
let defaultsRequests = {};

const listeners = new Set();
// Who hears that a comparison ended (the system notifications, shared/attention).
const endListeners = new Set();
let snapshot = null;
let status = "idle";

const newKey = () => {
  nextKey += 1;
  return `m${nextKey}`;
};

const statusOf = () => {
  if (job) {
    return "streaming";
  }
  if (queue.length > 0) {
    return "queued";
  }
  if (unseen === "error") {
    return "error-unseen";
  }
  if (unseen === "done") {
    return "done-unseen";
  }
  return "idle";
};

// A queued item as the page lists it: a prompt the user sent, or a panel's
// regenerated answer (named by the panel's model).
const queuedView = (item) => ({
  id: item.id,
  kind: item.panelId === null ? "prompt" : "regenerate",
  panelId: item.panelId,
  model: item.panelId === null ? null : (findPanel(item.panelId)?.selectedModel ?? ""),
  question: item.prompt.question,
  images: item.prompt.images,
  attachmentNames: item.prompt.attachmentPaths.map(baseName),
});

function buildSnapshot() {
  return Object.freeze({
    models,
    panels,
    running: job !== null,
    // What the running job is: a comparison (null) or one panel's
    // regenerated answer (that panel's id).
    runningPanelId: job ? job.item.panelId : null,
    // What waits its turn, in order: prompts and regenerated answers.
    queue: queue.map(queuedView),
    // Something of the Arena's waits for the slot.
    waiting: queue.length > 0,
    status,
  });
}

function publish() {
  status = statusOf();
  snapshot = buildSnapshot();
  listeners.forEach((listener) => listener());
}

const findPanel = (panelId) => panels.find((p) => p.id === panelId);

const updatePanel = (panelId, change) => {
  panels = panels.map((p) => (p.id === panelId ? { ...p, ...change(p) } : p));
};

// One message of one panel, by its key: a message taken back or replaced
// meanwhile is simply not found, and a late event is dropped.
const updateMessage = (panelId, key, change) => {
  const panel = findPanel(panelId);
  if (!panel || !panel.messages.some((m) => m.key === key)) {
    return;
  }
  updatePanel(panelId, (p) => ({
    messages: p.messages.map((m) => (m.key === key ? change(m) : m)),
  }));
};

const messageOf = (panelId, key) => findPanel(panelId)?.messages.find((m) => m.key === key);

// ---------------------------------------------------------------------------
// Panels

function makePanel(modelName = "") {
  const selectedModel = modelName || (models[0]?.name ?? "");
  const panel = {
    id: nextPanelId,
    selectedModel,
    ...defaultsFor(models.find((m) => m.name === selectedModel)),
    touched: UNTOUCHED,
    customPrompt: "",
    messages: [],
  };
  nextPanelId += 1;
  return panel;
}

// A panel is model-scoped (#388, #609): its sliders show ITS model's
// recommended sampling (`sampling_defaults` on the /llms/local row) until the
// values the model starts from arrive (`GET /llms/{id}/conversation_defaults`:
// saved with /config global, else recommended).
function loadPanelDefaults(panelId, model) {
  if (!model) {
    return;
  }
  const request = (defaultsRequests[panelId] ?? 0) + 1;
  defaultsRequests[panelId] = request;
  apiClient
    .get(`/llms/${model.id}/conversation_defaults`)
    .then((resolved) => {
      if (defaultsRequests[panelId] !== request || !findPanel(panelId)) return;
      updatePanel(panelId, (p) => ({
        temperature: seeded(resolved?.temperature, p.temperature, p.touched.temperature),
        topP: seeded(resolved?.top_p, p.topP, p.touched.topP),
      }));
      publish();
    })
    .catch((error) => {
      // The sliders keep the model's recommended values, and the panel
      // still leaves its values to the backend.
      if (defaultsRequests[panelId] !== request) return;
      log.warn(
        `Could not read the conversation defaults of model ${model.id} for panel ${panelId}`,
        error
      );
    });
}

/**
 * The page read the local models. The first time, the two first panels are
 * built on the first two models; afterwards the panels (and a comparison
 * running) are kept as they are, only the model list is refreshed — except a
 * panel built while no model was on disk, which gets the model at its place.
 */
export function initArena(localModels) {
  models = Array.isArray(localModels) ? localModels : [];
  if (panels.length === 0) {
    panels = Array.from({ length: INITIAL_PANELS }, (_, i) =>
      makePanel(models[i % models.length]?.name)
    );
    panels.forEach((panel) =>
      loadPanelDefaults(
        panel.id,
        models.find((m) => m.name === panel.selectedModel)
      )
    );
  } else {
    revalidatePanels();
  }
  publish();
}

// A panel whose model is no longer on disk (deleted, or none was when the
// panel was built) takes the one an update replaced it with, else the model at
// its place in the list, or none when the list is empty: a run never posts a
// model that is gone.
function revalidatePanels() {
  panels.forEach((panel, i) => {
    if (models.some((m) => m.name === panel.selectedModel)) {
      return;
    }
    const successor = successorIn(models, { name: panel.selectedModel });
    const replacement = (successor ?? models[i % models.length])?.name ?? "";
    if (replacement !== panel.selectedModel) {
      setPanelModel(panel.id, replacement);
    }
  });
}

// The model list is read again before each job: models deleted or added while
// the Arena was not shown are seen before anything is posted. A failed read
// keeps the list known so far.
async function refreshModels() {
  try {
    const fresh = await apiClient.get("/llms/local");
    if (Array.isArray(fresh)) {
      models = fresh;
    }
  } catch (error) {
    log.warn("Could not read the local models again before an Arena run", error);
  }
  revalidatePanels();
}

/** Adds a panel (up to MAX_PANELS) on the next model; returns its id. */
export function addPanel() {
  if (panels.length >= MAX_PANELS) {
    return null;
  }
  const panel = makePanel(models[panels.length % models.length]?.name || "");
  panels = [...panels, panel];
  loadPanelDefaults(
    panel.id,
    models.find((m) => m.name === panel.selectedModel)
  );
  publish();
  return panel.id;
}

/** Removes a panel, never the last one. */
export function removePanel(panelId) {
  if (panels.length <= 1) {
    return;
  }
  panels = panels.filter((p) => p.id !== panelId);
  delete defaultsRequests[panelId];
  publish();
}

// Switching a panel's model re-defaults its sampling to the new model's
// values, touched or not (#388): the arena compares MODELS, and a model is
// compared at its own defaults.
export function setPanelModel(panelId, modelName) {
  const model = models.find((m) => m.name === modelName);
  updatePanel(panelId, () => ({
    selectedModel: modelName,
    ...defaultsFor(model),
    touched: UNTOUCHED,
  }));
  publish();
  loadPanelDefaults(panelId, model);
}

/** A slider the user moved is sent from then on (until the model changes). */
export function setPanelSampling(panelId, { temperature, topP }) {
  updatePanel(panelId, (p) => ({
    temperature,
    topP,
    touched: {
      temperature: p.touched.temperature || temperature !== p.temperature,
      topP: p.touched.topP || topP !== p.topP,
    },
  }));
  publish();
}

export function setPanelPrompt(panelId, customPrompt) {
  updatePanel(panelId, () => ({ customPrompt }));
  publish();
}

// ---------------------------------------------------------------------------
// Streaming

// A panel's answer after a stream event that is more than text: a note
// opening the answer (#764), an `error` that ends it (the red line below what
// streamed, exactly one blank line between them) or an empty-answer line
// (#554). The kind of a note, and the kind and numbers of a curated turn, join
// the panel's trace as a conversation persists them (#690): the sentences are
// translated at display from them, like a conversation's.
const withEvent = (message, event) => {
  const text = event.text || "";
  const head = message.content.replace(/\n+$/, "");
  const kinds = [
    ...(event.notice ? [{ t: "notice", ...event.notice }] : []),
    ...(event.curated_error ? [{ t: "curated_error", ...event.curated_error }] : []),
  ];
  return {
    ...message,
    content: event.t === "error" ? (head ? `${head}\n\n${text}` : text) : message.content + text,
    error: event.t === "error" || message.error === true,
    trace: kinds.length > 0 ? [...(message.trace || []), ...kinds] : message.trace,
  };
};

// One panel's request. Its model, sampling and custom prompt are read now, at
// dispatch: a queued prompt runs with the panel as it is when its turn comes.
async function runPanel(running, target, paint) {
  const { panelId, answerKey } = target;
  const { prompt } = running.item;
  const panel = findPanel(panelId);
  const llm = panel && models.find((m) => m.name === panel.selectedModel);
  if (!llm) {
    updateMessage(panelId, answerKey, (m) => ({
      ...m,
      missingModel: true,
      content: m.content + i18n.t("arena:panel.modelNotFound"),
    }));
    paint.now();
    return;
  }
  try {
    await askArena({
      question: prompt.question,
      images: prompt.images,
      // The arena keeps no history, so it has no use for the images'
      // filesystem paths; documents are sent by path because the backend is
      // the one that reads them (#492).
      attachments: prompt.attachmentPaths,
      llmId: llm.id,
      // null: the backend applies the model's saved or recommended value.
      temperature: panel.touched.temperature ? panel.temperature : null,
      topP: panel.touched.topP ? panel.topP : null,
      customPrompt: panel.customPrompt,
      signal: running.controller.signal,
      onStreamEvent: (event) => {
        if (event?.t === "answer" && !event.curated_error && !event.notice) {
          updateMessage(panelId, answerKey, (m) => ({
            ...m,
            content: m.content + (event.text || ""),
          }));
          paint.coalesce();
        } else if (event?.t === "answer" || event?.t === "error") {
          updateMessage(panelId, answerKey, (m) => withEvent(m, event));
          paint.now();
        } else if (event?.t === "answer_retracted") {
          // What the model wrote before calling a tool was narration
          // (#297): it leaves the end of the answer (a panel shows no
          // reasoning). A text that is not that end is left in place.
          const text = event.text || "";
          updateMessage(panelId, answerKey, (m) =>
            text && m.content.endsWith(text)
              ? { ...m, content: m.content.slice(0, m.content.length - text.length) }
              : m
          );
          paint.now();
        }
      },
    });
  } catch (error) {
    // A stop or a take back is the user's: not an error, and the panel keeps
    // whatever it streamed.
    if (error?.name === "AbortError" || running.controller.signal.aborted) {
      return;
    }
    log.error(`Arena query failed for panel ${panelId} (model ${panel.selectedModel})`, error);
    // The error is flagged on the message itself rather than sniffed from
    // its (language-dependent) text.
    updateMessage(panelId, answerKey, (m) => ({
      ...m,
      error: true,
      content: m.content + i18n.t("arena:panel.error"),
    }));
    paint.now();
  }
}

const userMessageOf = (prompt, key) => ({
  key,
  role: "user",
  content: prompt.question,
  images: prompt.images,
  // Attached documents (#492): the arena keeps no history, so their names
  // live for this session only, like the image thumbnails.
  attachmentNames: prompt.attachmentPaths.map(baseName),
  prompt,
});

// The job's bubbles: a comparison adds the prompt and an empty answer to
// every panel; a regenerated answer replaces the panel's last answer (the
// prompt stays). A panel removed meanwhile, or with no answer to replace, has
// nothing to run.
function placeBubbles(item) {
  const targets = [];
  if (item.panelId === null) {
    panels = panels.map((panel) => {
      const target = { panelId: panel.id, userKey: newKey(), answerKey: newKey() };
      targets.push(target);
      return {
        ...panel,
        messages: [
          ...panel.messages,
          userMessageOf(item.prompt, target.userKey),
          { key: target.answerKey, role: "llm", content: "" },
        ],
      };
    });
    return targets;
  }
  const panel = findPanel(item.panelId);
  const last = panel?.messages[panel.messages.length - 1];
  if (!last || last.role === "user") {
    return targets;
  }
  const target = { panelId: panel.id, userKey: null, answerKey: newKey() };
  targets.push(target);
  updatePanel(panel.id, (p) => ({
    messages: [...p.messages.slice(0, -1), { key: target.answerKey, role: "llm", content: "" }],
  }));
  return targets;
}

// A panel's answer failed: a red error, or no model to ask.
const failed = (message) => !message || message.error === true || message.missingModel === true;

function finishJob(running) {
  if (job !== running) {
    return;
  }
  const aborted = running.controller.signal.aborted;
  // The outcome is per panel: the job failed only when every panel of it
  // failed; one answer is enough for it to be ready.
  const allFailed =
    running.targets.length > 0 &&
    running.targets.every((target) => failed(messageOf(target.panelId, target.answerKey)));
  // An answer stopped before its first word says so, muted, in its place.
  if (aborted) {
    running.targets.forEach((target) =>
      updateMessage(target.panelId, target.answerKey, (m) =>
        m.content === "" ? { ...m, interrupted: true } : m
      )
    );
  }
  job = null;
  // The job ended out of sight (another page, a hidden window): the sidebar
  // says so until the Arena is shown, its outcome replacing an older one. A
  // job the user stopped has no outcome, and one seen ends nothing unseen.
  const seen = viewing && !(typeof document !== "undefined" && document.hidden);
  if (!aborted && !seen) {
    unseen = allFailed ? "error" : "done";
  }
  // As in a conversation, a failure stops the queue: when every panel failed
  // the queued prompts come back into the Arena's composer and nothing is
  // sent by itself. A partial failure keeps the queue going.
  if (!aborted && allFailed && queue.length > 0) {
    restoreToComposer(drainQueue());
  }
  publish();
  // Announced only after a real end: not a stop nor a take-back, and not a
  // regenerate that had no answer to replace. After the publication: a
  // listener reads the status this end set.
  if (!aborted && running.targets.length > 0) {
    announceEnd({
      outcome: allFailed ? "failed" : "answered",
      queued: queue.length,
      answers: running.finished.map((target) => {
        const message = messageOf(target.panelId, target.answerKey);
        return { content: message?.content ?? "", failed: failed(message) };
      }),
    });
  }
}

function announceEnd(event) {
  endListeners.forEach((listener) => {
    try {
      listener(event);
    } catch (error) {
      // A listener's defect must not keep the comparison from ending (the
      // slot is released after this): recorded here, where it is caught.
      log.error("An Arena-ended listener failed", error);
    }
  });
}

async function dispatch(item) {
  const release = await requestSlot("arena", "arena");
  if (item.cancelled) {
    release();
    return;
  }
  await refreshModels();
  if (item.cancelled) {
    release();
    return;
  }
  queue = queue.filter((queued) => queued !== item);
  // `finished`: the targets in the order their panel ended.
  const running = { item, controller: new AbortController(), targets: [], finished: [] };
  job = running;
  running.targets = placeBubbles(item);
  publish();
  const paint = makeCoalescer(publish);
  try {
    await Promise.all(
      running.targets.map((target) =>
        runPanel(running, target, paint).finally(() => running.finished.push(target))
      )
    );
  } finally {
    paint.stop();
    finishJob(running);
    release();
  }
}

function enqueue(prompt, panelId) {
  nextKey += 1;
  const item = { id: `q${nextKey}`, prompt, panelId, cancelled: false };
  queue = [...queue, item];
  publish();
  dispatch(item);
}

// ---------------------------------------------------------------------------
// API

/**
 * Sends a prompt to every panel. Runs at once when nothing holds the engine;
 * otherwise waits its turn in the Arena's queue (behind the comparison
 * running, or a conversation's answer) and runs by itself, page shown or not.
 */
export function sendArena({ question = "", images = [], imagePaths = [], attachments = [] } = {}) {
  if (!question.trim() && images.length === 0 && attachments.length === 0) {
    return;
  }
  enqueue({ question, images, imagePaths, attachmentPaths: attachments }, null);
}

/**
 * Regenerates one panel's last answer: the last prompt, asked again of that
 * panel's model (with its current settings), replaces that answer only.
 */
export function regeneratePanel(panelId) {
  const panel = findPanel(panelId);
  const lastUser = panel && [...panel.messages].reverse().find((m) => m.role === "user");
  if (!lastUser) {
    return;
  }
  enqueue(lastUser.prompt, panelId);
}

/** Stops the job running: every panel ends, keeping what it wrote. */
export function stopArena() {
  job?.controller.abort();
}

const promptOut = (item) => ({
  question: item.prompt.question,
  images: item.prompt.images,
  imagePaths: item.prompt.imagePaths,
  attachments: item.prompt.attachmentPaths,
});

// Empties the queue: every item is cancelled, and the prompts are returned
// in order. A panel's regenerated answer waiting is dropped (its prompt is
// still in the panel).
function drainQueue() {
  const taken = queue.filter((item) => item.panelId === null).map(promptOut);
  queue.forEach((item) => {
    item.cancelled = true;
  });
  queue = [];
  return taken;
}

/**
 * Stop with jobs waiting: they leave the queue, and the prompts are returned
 * in order, for the composer's `restore`. Nothing is posted.
 */
export function takeQueuedArena() {
  if (queue.length === 0) {
    return [];
  }
  const taken = drainQueue();
  publish();
  return taken;
}

/**
 * One queued item clicked: it leaves the queue. A prompt is returned for the
 * composer; a regenerated answer is cancelled (null).
 */
export function takeQueuedItem(itemId) {
  const item = queue.find((queued) => queued.id === itemId);
  if (!item) {
    return null;
  }
  item.cancelled = true;
  queue = queue.filter((queued) => queued !== item);
  publish();
  return item.panelId === null ? promptOut(item) : null;
}

/**
 * Puts prompts back into the Arena's composer, in order, above what is typed:
 * the texts joined by a blank line, the images and documents appended. Queued
 * for whichever Arena composer is alive, now or when the page is shown again.
 */
export function restoreToComposer(prompts) {
  if (prompts.length === 0) {
    return;
  }
  queueRestore(ARENA_DRAFT_KEY, {
    text: prompts
      .map((prompt) => prompt.question)
      .filter((text) => text.trim() !== "")
      .join("\n\n"),
    images: prompts.flatMap((prompt) => prompt.images),
    imagePaths: prompts.flatMap((prompt) => prompt.imagePaths),
    attachments: prompts.flatMap((prompt) =>
      prompt.attachments.map((path) => ({ name: baseName(path), path }))
    ),
  });
}

/**
 * Takes back the prompt of the comparison running: it stops, its exchange
 * leaves every panel, and the prompt is returned followed by the queued ones,
 * in order (all of them go back into the composer). Nothing to tell the
 * backend: the Arena persists nothing. Null when no comparison runs.
 */
export function takeBackArena() {
  if (!job || job.item.panelId !== null) {
    return null;
  }
  const running = job;
  const keys = new Set(running.targets.flatMap((t) => [t.userKey, t.answerKey]));
  panels = panels.map((panel) =>
    panel.messages.some((m) => keys.has(m.key))
      ? { ...panel, messages: panel.messages.filter((m) => !keys.has(m.key)) }
      : panel
  );
  const queued = takeQueuedArena();
  running.controller.abort();
  publish();
  return [promptOut(running.item), ...queued];
}

/**
 * Whether the Arena page is shown: what decides a comparison ends seen, and
 * what clears the unseen state.
 */
export function setArenaViewing(shown) {
  viewing = Boolean(shown);
  if (viewing && unseen && !(typeof document !== "undefined" && document.hidden)) {
    unseen = null;
    publish();
  }
}

// A comparison that ended while the window was hidden marked the Arena unseen
// even though its page is the one shown: it is seen the moment the window
// comes back to it.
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

/** Whether the Arena page is shown now. */
export function arenaViewed() {
  return viewing;
}

/**
 * Hears every comparison or regenerated answer that ended on its own, never
 * one the user stopped or took back: `{outcome: "answered"|"failed", queued,
 * answers: [{content, failed}]}`, the answers in the order their panels
 * finished, `queued` what still waits in the Arena's queue. Called after the
 * status changed. Returns the unsubscribe function.
 */
export function onArenaEnded(listener) {
  endListeners.add(listener);
  return () => endListeners.delete(listener);
}

export function subscribeArena(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** The immutable snapshot (stable between changes). */
export function getArenaSnapshot() {
  return snapshot;
}

/**
 * The Arena's status, in the conversations' vocabulary: "streaming",
 * "queued", "done-unseen", "error-unseen" or "idle". A string, so the sidebar
 * re-renders only when it changes (never on a token).
 */
export function getArenaStatus() {
  return status;
}

/** Test helper: abort everything and forget the panels. */
export function resetArenaStore() {
  queue.forEach((item) => {
    item.cancelled = true;
  });
  queue = [];
  job?.controller.abort();
  job = null;
  models = [];
  panels = [];
  nextPanelId = 0;
  unseen = null;
  viewing = false;
  defaultsRequests = {};
  endListeners.clear();
  publish();
}

publish();
