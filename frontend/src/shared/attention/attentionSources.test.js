import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";

// The sources the notifications and the badges follow, wired to the real
// stores: the conversations, and the Arena on its own store.

vi.mock("../../services/api/client", () => ({
  default: { get: vi.fn(async () => []) },
  tracedFetch: vi.fn(),
}));

import { ATTENTION_SOURCES } from "./attentionSources";
import { resetArenaStore, setArenaViewing } from "../turns/arenaStore";

beforeEach(() => {
  resetArenaStore();
});
afterEach(() => {
  resetArenaStore();
});

describe("ATTENTION_SOURCES", () => {
  it("follows the conversations and the Arena", () => {
    expect(ATTENTION_SOURCES.map((source) => source.source)).toEqual(["conversation", "arena"]);
  });

  it("reads the Arena's own store: what is viewed and what is unseen", () => {
    const arena = ATTENTION_SOURCES.find((source) => source.source === "arena");
    expect(arena.unseenKeys()).toEqual([]);
    setArenaViewing(true);
    expect(arena.isDisplayed("arena")).toBe(true);
    setArenaViewing(false);
    expect(arena.isDisplayed("arena")).toBe(false);
    expect(arena.pathFor("arena")).toBe("/erudi/arena");
  });
});
