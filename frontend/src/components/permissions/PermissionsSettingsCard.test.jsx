// @vitest-environment jsdom
import React from "react";
import { afterEach, beforeEach, describe, it, expect, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";

const { getMock, putMock } = vi.hoisted(() => ({ getMock: vi.fn(), putMock: vi.fn() }));
vi.mock("../../services/api/client", () => ({
  default: { get: getMock, put: putMock },
  apiClient: { get: getMock, put: putMock },
}));

import PermissionsSettingsCard from "./PermissionsSettingsCard";

const GLOBAL = {
  mode: "ask",
  rules: [
    { tool_key: "web_search", group: "search", decision: "ask" },
    { tool_key: "knowledge_base", group: "search", decision: "allow" },
    { tool_key: "calculator", group: "other", decision: "allow" },
    { tool_key: "mcp.github.create_issue", group: "mcp", decision: "ask" },
  ],
};

beforeEach(() => {
  getMock.mockReset();
  putMock.mockReset();
  getMock.mockResolvedValue(GLOBAL);
});
afterEach(cleanup);

const rule = (key) =>
  screen.getAllByTestId("permission-rule").find((row) => row.dataset.toolKey === key);

describe("the Settings permissions card", () => {
  it("shows the mode and every rule the backend lists, grouped, labelled", async () => {
    render(<PermissionsSettingsCard />);
    await screen.findAllByTestId("permission-rule");
    expect(getMock).toHaveBeenCalledWith("/permissions/");
    const card = screen.getByTestId("settings-permissions");
    expect(card.textContent).toContain("Agent permissions");
    expect(screen.getByTestId("permission-mode-ask").getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByTestId("permission-mode-auto").getAttribute("aria-pressed")).toBe("false");
    expect(screen.getByTestId("permission-mode-never_ask").textContent).toContain("Never ask");
    expect(card.textContent).toContain("Search and memory");
    expect(card.textContent).toContain("Other tools");
    expect(card.textContent).toContain("MCP");
    expect(rule("web_search").textContent).toContain("Web search");
    expect(rule("web_search").textContent).toContain("search the internet");
    // A tool the catalog does not know shows its key.
    expect(rule("mcp.github.create_issue").textContent).toContain("mcp.github.create_issue");
    const ask = within(rule("web_search")).getByTestId("permission-rule-ask");
    expect(ask.getAttribute("aria-pressed")).toBe("true");
  });

  it("offers no Allow for what always asks", async () => {
    getMock.mockResolvedValue({
      mode: "never_ask",
      rules: [{ tool_key: "skill.install", group: "other", decision: "ask" }],
    });
    render(<PermissionsSettingsCard />);
    await screen.findAllByTestId("permission-rule");
    const install = within(rule("skill.install"));
    expect(install.queryByTestId("permission-rule-allow")).toBeNull();
    expect(install.getByTestId("permission-rule-ask").getAttribute("aria-pressed")).toBe("true");
    expect(install.getByTestId("permission-rule-refuse")).toBeTruthy();
    expect(rule("skill.install").textContent).toContain("Install a skill");
  });

  it("sends a mode change alone and shows what the backend answers", async () => {
    putMock.mockResolvedValue({ ...GLOBAL, mode: "never_ask" });
    render(<PermissionsSettingsCard />);
    fireEvent.click(await screen.findByTestId("permission-mode-never_ask"));
    expect(putMock).toHaveBeenCalledWith("/permissions/", { mode: "never_ask" });
    await waitFor(() =>
      expect(screen.getByTestId("permission-mode-never_ask").getAttribute("aria-pressed")).toBe(
        "true"
      )
    );
  });

  it("sends one rule's decision", async () => {
    putMock.mockResolvedValue({
      ...GLOBAL,
      rules: GLOBAL.rules.map((r) =>
        r.tool_key === "calculator" ? { ...r, decision: "refuse" } : r
      ),
    });
    render(<PermissionsSettingsCard />);
    await screen.findAllByTestId("permission-rule");
    fireEvent.click(within(rule("calculator")).getByTestId("permission-rule-refuse"));
    expect(putMock).toHaveBeenCalledWith("/permissions/", {
      rules: [{ tool_key: "calculator", decision: "refuse" }],
    });
    await waitFor(() =>
      expect(
        within(rule("calculator"))
          .getByTestId("permission-rule-refuse")
          .getAttribute("aria-pressed")
      ).toBe("true")
    );
  });

  it("puts back what was there when the save fails, and says so", async () => {
    putMock.mockRejectedValue(new Error("HTTP 500"));
    render(<PermissionsSettingsCard />);
    fireEvent.click(await screen.findByTestId("permission-mode-auto"));
    await screen.findByRole("alert");
    expect(screen.getByRole("alert").textContent).toBe("The change could not be saved.");
    expect(screen.getByTestId("permission-mode-ask").getAttribute("aria-pressed")).toBe("true");
  });

  it("says when the permissions cannot be read", async () => {
    getMock.mockRejectedValue(new Error("HTTP 500"));
    render(<PermissionsSettingsCard />);
    expect((await screen.findByRole("alert")).textContent).toBe(
      "The permissions could not be read."
    );
  });
});
