import { describe, it, expect } from "vitest";
import { matchPath } from "react-router-dom";
import {
  ARENA_PATH,
  CONVERSATION_ROUTE,
  DIAGNOSTICS_PATH,
  HOME_PATH,
  KNOWLEDGE_BASE_PATH,
  MODELS_PATH,
  SETTINGS_PATH,
  conversationPath,
  homeWithModelPath,
  isConversationPath,
  knowledgeBaseWithModelPath,
} from "./routes";

// App.jsx declares its routes with these constants, and every navigation uses
// them. The conversation route is plural: a singular one silently hit the
// catch-all redirect (#133). Diagnostics is a page of its own, not a section
// of Settings: under HashRouter a second "#" in its path is something the
// browser cannot follow. The home page keeps the path of the former chat page:
// the `?model=` deep links and the end-to-end suite open it.
describe("route paths", () => {
  it("name the app's pages", () => {
    expect(HOME_PATH).toBe("/erudi/chat");
    expect(MODELS_PATH).toBe("/erudi/models");
    expect(ARENA_PATH).toBe("/erudi/arena");
    expect(KNOWLEDGE_BASE_PATH).toBe("/erudi/attach_knowledge_base");
    expect(SETTINGS_PATH).toBe("/erudi/settings");
    expect(DIAGNOSTICS_PATH).toBe("/erudi/diagnostics");
  });

  it("build a conversation's path that its route matches", () => {
    expect(conversationPath(42)).toBe("/erudi/conversations/42");
    expect(matchPath(CONVERSATION_ROUTE, conversationPath("abc"))?.params.id).toBe("abc");
    expect(isConversationPath(conversationPath(7))).toBe(true);
    expect(isConversationPath(HOME_PATH)).toBe(false);
    expect(isConversationPath(undefined)).toBe(false);
  });

  it("carry a model in the query, encoded", () => {
    expect(homeWithModelPath("Qwen 3/4B")).toBe("/erudi/chat?model=Qwen%203%2F4B");
    expect(homeWithModelPath(7)).toBe("/erudi/chat?model=7");
    expect(knowledgeBaseWithModelPath("A&B")).toBe("/erudi/attach_knowledge_base?model=A%26B");
  });
});
