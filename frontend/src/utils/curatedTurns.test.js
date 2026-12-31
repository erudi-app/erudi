import { describe, it, expect, afterEach } from "vitest";
import i18n from "../i18n";
import { curatedTurnText, withCuratedTurn } from "./curatedTurns";
import { curatedErrorOf } from "./traceEvents";
import { ERROR_SENTINEL as SENTINEL } from "./messageContent";

// #690.2: a curated turn is translated at display from the trace's
// {"t":"curated_error","kind","params","text"}, numbers in the interface
// language's format, replacing exactly the stored English line (`text`); a
// kind the interface does not know, or a line not found, keeps the content as
// stored.

const memory = {
  t: "curated_error",
  kind: "memory_overflow",
  params: { prompt_tokens: 13531, context_tokens: 8584 },
};

afterEach(async () => {
  await i18n.changeLanguage("en");
});

describe("curatedErrorOf", () => {
  it("finds the curated event of a trace, null for a turn without one", () => {
    expect(curatedErrorOf([{ t: "thinking", text: "x" }, memory])).toBe(memory);
    // An older turn, an ordinary answer.
    expect(curatedErrorOf(null)).toBeNull();
    expect(curatedErrorOf([])).toBeNull();
    expect(curatedErrorOf([{ t: "error_detail", text: "boom" }])).toBeNull();
  });
});

describe("curatedTurnText", () => {
  it("writes the memory overflow with its numbers in the interface language's format", async () => {
    await i18n.changeLanguage("fr");
    expect(curatedTurnText(memory)).toBe(
      "Cette conversation dépasse ce que la mémoire de votre ordinateur peut contenir pour ce modèle (la requête demande environ 13 531 tokens ; la mémoire en permet 8 584). Démarrez une nouvelle conversation, envoyez moins de texte à la fois ou passez à un modèle plus petit."
    );
  });

  it("has a sentence for every kind", () => {
    const kinds = {
      context_overflow: { prompt_tokens: 9030, context_tokens: 8192 },
      context_overflow_unsized: {},
      memory_overflow: { prompt_tokens: 13531, context_tokens: 8584 },
      steps_too_long: { prompt_tokens: 13531, context_tokens: 8584 },
      steps_too_long_memory: { prompt_tokens: 13531, context_tokens: 8584 },
      summary_failed_after_steps: { prompt_tokens: 9030, context_tokens: 8192 },
      prefill_timeout: { minutes: 5 },
      decode_timeout: { seconds: 120 },
      loop_limit: {},
      metal_out_of_memory: {},
      empty_answer_length: {},
      empty_answer_stop: {},
      empty_answer_after_tools: {},
      tool_call_cut: {},
    };
    for (const [kind, params] of Object.entries(kinds)) {
      const text = curatedTurnText({ t: "curated_error", kind, params });
      expect(text, kind).toBeTruthy();
      expect(text, kind).not.toMatch(/\{\{|\}\}/);
      expect(text, kind).not.toContain(SENTINEL);
    }
  });

  it("is null for a kind the interface does not know", () => {
    expect(curatedTurnText({ t: "curated_error", kind: "a_future_kind", params: {} })).toBeNull();
    expect(curatedTurnText({ t: "curated_error", kind: "errors.network", params: {} })).toBeNull();
    expect(curatedTurnText(null)).toBeNull();
  });
});

describe("withCuratedTurn", () => {
  const STOP_EN =
    "The model finished its turn without writing an answer. Send a follow-up asking it to continue.";
  const STOP_FR =
    "Le modèle a terminé son tour sans écrire de réponse. Envoyez un message lui demandant de continuer.";
  const LOOP_EN = "The model reached the limit of steps for one answer before writing it.";
  const stop = [{ t: "curated_error", kind: "empty_answer_stop", params: {}, text: STOP_EN }];
  const loop = [{ t: "curated_error", kind: "loop_limit", params: {}, text: LOOP_EN }];
  const APOLOGY_EN =
    "[ERROR_MESSAGE_SYSTEM] I apologize, but I encountered an error while generating a response. Please try asking your question again.";

  it("replaces the stored red line, keeping what streamed above it", async () => {
    await i18n.changeLanguage("zh");
    expect(withCuratedTurn(`Half an answer\n\n${SENTINEL} ${LOOP_EN}`, loop)).toBe(
      `Half an answer\n\n${SENTINEL} 模型在写出回答之前已达到单次回答的步骤上限。这些步骤已完成的操作会保留。请发送后续消息让它继续，或一次少提一些要求。`
    );
  });

  it("keeps what the same turn added after the line (a later failure's apology)", async () => {
    await i18n.changeLanguage("fr");
    const after = `\n\n${APOLOGY_EN}`;
    expect(withCuratedTurn(`${STOP_EN}${after}`, stop)).toBe(`${STOP_FR}${after}`);
  });

  it("shows the content as stored when the line is not in it", async () => {
    await i18n.changeLanguage("fr");
    expect(withCuratedTurn("Something else entirely.", stop)).toBe("Something else entirely.");
  });

  it("shows the content as stored without a usable trace", async () => {
    await i18n.changeLanguage("fr");
    const stored = `${SENTINEL} ${LOOP_EN}`;
    expect(withCuratedTurn(stored, null)).toBe(stored);
    expect(withCuratedTurn(stored, [{ t: "curated_error", kind: "loop_limit", params: {} }])).toBe(
      stored
    );
    expect(
      withCuratedTurn(stored, [
        { t: "curated_error", kind: "a_future_kind", params: {}, text: LOOP_EN },
      ])
    ).toBe(stored);
  });
});
