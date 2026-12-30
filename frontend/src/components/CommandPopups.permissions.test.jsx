// @vitest-environment jsdom
import React from "react";
import PropTypes from "prop-types";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, act } from "@testing-library/react";

// /permissions opens this conversation's permissions window; a mode change
// that refused a waiting card hands the page its re-read.

const { getMock, putMock } = vi.hoisted(() => ({ getMock: vi.fn(), putMock: vi.fn() }));
vi.mock("../services/api/client", () => ({
  default: { get: getMock, put: putMock, patch: vi.fn() },
  apiClient: { get: getMock, put: putMock, patch: vi.fn() },
}));
vi.mock("react-router-dom", () => ({ useNavigate: () => vi.fn() }));

import CommandPopups from "./CommandPopups.jsx";
import useConversationSettings from "../shared/hooks/useConversationSettings";

const MODEL = { id: 1, name: "Qwen3-4B" };

function Harness({ conversations, onPermissionsSettled }) {
  const settings = useConversationSettings(7);
  const [command, setCommand] = React.useState({ name: "permissions", arg: null });
  return (
    <CommandPopups
      command={command}
      onClose={() => setCommand(null)}
      onCommand={setCommand}
      settings={settings}
      model={MODEL}
      models={[MODEL]}
      onPickModel={vi.fn()}
      conversations={conversations}
      onPermissionsSettled={onPermissionsSettled}
    />
  );
}

Harness.propTypes = {
  conversations: PropTypes.array,
  onPermissionsSettled: PropTypes.func,
};

beforeEach(() => {
  getMock.mockReset();
  putMock.mockReset();
  getMock.mockImplementation(async (path) =>
    path === "/conversations/7/permissions"
      ? { mode: "ask", effective_mode: "ask", rules: [], pending_approval_id: "ap-1" }
      : null
  );
});
afterEach(cleanup);

describe("/permissions", () => {
  it("opens the conversation's permissions window", async () => {
    const onPermissionsSettled = vi.fn();
    putMock.mockResolvedValue({
      mode: "never_ask",
      effective_mode: "never_ask",
      rules: [],
      pending_approval_id: null,
      settled: true,
    });
    render(<Harness conversations={[{ id: "7" }]} onPermissionsSettled={onPermissionsSettled} />);
    await screen.findByTestId("permissions-window");
    fireEvent.click(await screen.findByTestId("conversation-permission-mode-never_ask"));
    await act(async () => {});
    expect(putMock).toHaveBeenCalledWith("/conversations/7/permissions", { mode: "never_ask" });
    expect(onPermissionsSettled).toHaveBeenCalledTimes(1);
  });

  it("opens nothing outside a conversation", async () => {
    render(<Harness conversations={null} />);
    await act(async () => {});
    expect(screen.queryByTestId("permissions-window")).toBeNull();
  });
});
