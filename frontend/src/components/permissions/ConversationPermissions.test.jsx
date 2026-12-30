// @vitest-environment jsdom
import React from "react";
import { afterEach, beforeEach, describe, it, expect, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";

const { getMock, putMock, navigateMock } = vi.hoisted(() => ({
  getMock: vi.fn(),
  putMock: vi.fn(),
  navigateMock: vi.fn(),
}));
vi.mock("../../services/api/client", () => ({
  default: { get: getMock, put: putMock },
  apiClient: { get: getMock, put: putMock },
}));
vi.mock("react-router-dom", () => ({ useNavigate: () => navigateMock }));

import ConversationPermissions, { DraftPermissionMode } from "./ConversationPermissions";
import PermissionsWindow from "./PermissionsWindow";

const OWN = {
  mode: null,
  effective_mode: "auto",
  rules: [{ tool_key: "web_search", group: "search", decision: "allow" }],
  pending_approval_id: null,
};

beforeEach(() => {
  getMock.mockReset();
  putMock.mockReset();
  navigateMock.mockReset();
  getMock.mockResolvedValue(OWN);
});
afterEach(cleanup);

describe("a conversation's permissions", () => {
  it("shows its effective mode and its own rules", async () => {
    render(<ConversationPermissions conversations={[{ id: "7" }]} />);
    const row = await screen.findByTestId("conversation-permission-rule");
    expect(getMock).toHaveBeenCalledWith("/conversations/7/permissions");
    expect(row.dataset.toolKey).toBe("web_search");
    expect(row.textContent).toContain("Web search");
    expect(row.textContent).toContain("Allow");
    expect(
      screen.getByTestId("conversation-permission-mode-auto").getAttribute("aria-pressed")
    ).toBe("true");
  });

  it("sets the conversation's mode, and reads it again when a waiting card was refused", async () => {
    const onSettled = vi.fn();
    putMock.mockResolvedValue({ ...OWN, mode: "ask", effective_mode: "ask", settled: true });
    render(<ConversationPermissions conversations={[{ id: "7" }]} onSettled={onSettled} />);
    fireEvent.click(await screen.findByTestId("conversation-permission-mode-ask"));
    expect(putMock).toHaveBeenCalledWith("/conversations/7/permissions", { mode: "ask" });
    await waitFor(() => expect(onSettled).toHaveBeenCalledTimes(1));
    expect(
      screen.getByTestId("conversation-permission-mode-ask").getAttribute("aria-pressed")
    ).toBe("true");
  });

  it("removes a rule with a null decision", async () => {
    const onSettled = vi.fn();
    putMock.mockResolvedValue({ ...OWN, rules: [], settled: false });
    render(<ConversationPermissions conversations={[{ id: "7" }]} onSettled={onSettled} />);
    fireEvent.click(await screen.findByTestId("conversation-permission-rule-remove"));
    expect(putMock).toHaveBeenCalledWith("/conversations/7/permissions", {
      rules: [{ tool_key: "web_search", decision: null }],
    });
    await screen.findByText("No rule of this conversation's own.");
    expect(onSettled).not.toHaveBeenCalled();
  });

  it("sets the mode of several conversations at once, their rules under each label", async () => {
    getMock.mockImplementation(async (path) =>
      path.includes("/8/") ? { ...OWN, effective_mode: "ask", rules: [] } : OWN
    );
    putMock.mockResolvedValue({ ...OWN, mode: "never_ask", effective_mode: "never_ask" });
    const onModePicked = vi.fn();
    render(
      <ConversationPermissions
        conversations={[
          { id: "7", label: "alpha" },
          { id: "8", label: "beta" },
        ]}
        onModePicked={onModePicked}
      />
    );
    const mode = await screen.findByTestId("conversation-permission-mode-never_ask");
    // They differ: none is pressed.
    expect(screen.queryByRole("button", { pressed: true })).toBe(null);
    expect(screen.getByText("alpha").nextSibling.textContent).toContain("Web search");
    expect(screen.getByText("beta").nextSibling.textContent).toBe("No rule of this panel's own.");
    fireEvent.click(mode);
    await waitFor(() => expect(mode.getAttribute("aria-pressed")).toBe("true"));
    expect(putMock.mock.calls.map(([path]) => path)).toEqual([
      "/conversations/7/permissions",
      "/conversations/8/permissions",
    ]);
    expect(onModePicked.mock.calls).toEqual([
      ["7", "never_ask"],
      ["8", "never_ask"],
    ]);
  });

  it("says when a change cannot be saved", async () => {
    putMock.mockRejectedValue(new Error("HTTP 500"));
    render(<ConversationPermissions conversations={[{ id: "7" }]} />);
    fireEvent.click(await screen.findByTestId("conversation-permission-mode-never_ask"));
    expect((await screen.findByRole("alert")).textContent).toBe("The change could not be saved.");
  });
});

describe("the permissions window", () => {
  it("opens on the conversation's permissions, and its link goes to Settings, closing it", async () => {
    const onClose = vi.fn();
    render(<PermissionsWindow isOpen onClose={onClose} conversations={[{ id: "7" }]} />);
    const windowBody = await screen.findByTestId("permissions-window");
    expect(windowBody.querySelector('[data-testid="conversation-permissions"]')).toBeTruthy();
    expect(screen.getByText("Permissions of this conversation")).toBeTruthy();
    await screen.findByTestId("conversation-permission-rule");
    fireEvent.click(screen.getByTestId("permissions-window-settings-link"));
    expect(onClose).toHaveBeenCalled();
    expect(navigateMock).toHaveBeenCalledWith("/erudi/settings", {
      state: { focus: "permissions" },
    });
  });
});

describe("the draft's permission mode", () => {
  it("starts at the global mode, shows no rules, and hands the pick over", async () => {
    getMock.mockResolvedValue({ mode: "auto", rules: [] });
    const onChange = vi.fn();
    const { rerender } = render(<DraftPermissionMode value={null} onChange={onChange} />);
    await waitFor(() =>
      expect(
        screen.getByTestId("conversation-permission-mode-auto").getAttribute("aria-pressed")
      ).toBe("true")
    );
    expect(getMock).toHaveBeenCalledWith("/permissions/");
    expect(screen.getByTestId("conversation-permissions").dataset.draft).toBe("true");
    expect(screen.queryByTestId("conversation-permission-rule")).toBeNull();
    expect(screen.queryByText("No rule of this conversation's own.")).toBeNull();
    fireEvent.click(screen.getByTestId("conversation-permission-mode-never_ask"));
    expect(onChange).toHaveBeenCalledWith("never_ask");
    expect(putMock).not.toHaveBeenCalled();
    rerender(<DraftPermissionMode value="never_ask" onChange={onChange} />);
    expect(
      screen.getByTestId("conversation-permission-mode-never_ask").getAttribute("aria-pressed")
    ).toBe("true");
  });

  it("is usable even when the global mode cannot be read", async () => {
    getMock.mockRejectedValue(new Error("HTTP 500"));
    const onChange = vi.fn();
    render(<DraftPermissionMode value={null} onChange={onChange} />);
    await act(async () => {});
    fireEvent.click(screen.getByTestId("conversation-permission-mode-ask"));
    expect(onChange).toHaveBeenCalledWith("ask");
  });
});
