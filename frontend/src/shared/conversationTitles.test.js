import { describe, it, expect, beforeEach } from "vitest";
import {
  conversationName,
  rememberConversationTitles,
  resetConversationTitles,
} from "./conversationTitles";

// The conversations' names as the sidebar last listed them: what a system
// notification is titled with, read from memory instead of a request.

beforeEach(() => {
  resetConversationTitles();
});

describe("conversationTitles", () => {
  it("knows the names of the conversations listed, by string id", () => {
    rememberConversationTitles([
      { id: 7, name: "Trip to Lyon" },
      { id: "8", name: "Taxes" },
    ]);
    expect(conversationName("7")).toBe("Trip to Lyon");
    expect(conversationName(8)).toBe("Taxes");
    expect(conversationName("9")).toBe(null);
  });

  it("takes a newer list's name (a rename, a generated title)", () => {
    rememberConversationTitles([{ id: 7, name: "New Conversation" }]);
    rememberConversationTitles([{ id: 7, name: "Lyon by train" }]);
    expect(conversationName("7")).toBe("Lyon by train");
  });

  it("keeps the names a shorter list does not carry", () => {
    rememberConversationTitles([{ id: 7, name: "Trip to Lyon" }]);
    rememberConversationTitles([{ id: 8, name: "Taxes" }]);
    expect(conversationName("7")).toBe("Trip to Lyon");
  });

  it("ignores what is not a conversation row", () => {
    rememberConversationTitles([null, { id: 7 }, { name: "No id" }]);
    rememberConversationTitles(undefined);
    expect(conversationName("7")).toBe(null);
  });
});
