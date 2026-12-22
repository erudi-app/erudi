import { describe, it, expect } from "vitest";
import { DIAGNOSTICS_PATH, MODELS_PATH, SETTINGS_PATH, conversationPath } from "./routes";

// App.jsx declares its routes as literals; these constants are what every
// navigation uses, so each must name a route App declares. The conversation
// route is plural: a singular one silently hit the catch-all redirect (#133).
// Diagnostics is a page of its own, not a section of Settings: under
// HashRouter a second "#" in its path is something the browser cannot follow.
describe("route paths", () => {
  it("match the routes App.jsx declares", () => {
    expect(conversationPath(42)).toBe("/erudi/conversations/42");
    expect(conversationPath("abc")).toBe("/erudi/conversations/abc");
    expect(SETTINGS_PATH).toBe("/erudi/settings");
    expect(DIAGNOSTICS_PATH).toBe("/erudi/diagnostics");
    expect(MODELS_PATH).toBe("/erudi/models");
  });
});
