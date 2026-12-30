import { describe, it, expect } from "vitest";
import { rememberSuccessor, successorIn } from "./modelSuccessors";

const row = (id, name) => ({ id, name });

describe("modelSuccessors", () => {
  it("finds the model that replaced one that is gone, by id or by name", () => {
    rememberSuccessor(row(1, "Qwen3 4B"), 7);
    const models = [row(3, "Other"), row(7, "Qwen3.5 4B")];
    expect(successorIn(models, { id: 1 })).toBe(models[1]);
    expect(successorIn(models, { name: "Qwen3 4B" })).toBe(models[1]);
    expect(successorIn(models, { id: 3 })).toBeUndefined();
  });

  it("follows one update after another", () => {
    rememberSuccessor(row(1, "Qwen3 4B"), 7);
    rememberSuccessor(row(7, "Qwen3.5 4B"), 9);
    const models = [row(9, "Qwen4 4B")];
    expect(successorIn(models, { name: "Qwen3 4B" })).toBe(models[0]);
    expect(successorIn([], { name: "Qwen3 4B" })).toBeUndefined();
  });
});
