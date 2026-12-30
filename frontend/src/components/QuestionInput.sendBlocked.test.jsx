// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent } from "@testing-library/react";

// While a permission card waits for the user, the composer stays editable
// and Stop shows, but sending waits: the send button is disabled, its
// tooltip says why, Enter sends nothing, and the commands still run.

import QuestionInput from "./QuestionInput.jsx";
import { resetComposerDrafts } from "../shared/composerDrafts";
import { COMMAND_SCOPES, commandsFor } from "../utils/slashCommands";

const REASON = "Answer the permission request first";
const box = () => screen.getByTestId("composer-input");

beforeEach(() => resetComposerDrafts());
afterEach(cleanup);

describe("QuestionInput while a card waits", () => {
  it("keeps the text editable, shows Stop and a disabled send with its tooltip", () => {
    const onSend = vi.fn();
    const onStop = vi.fn();
    render(
      <QuestionInput
        draftKey="A"
        onSend={onSend}
        onStop={onStop}
        answering
        sendBlockedReason={REASON}
      />
    );
    fireEvent.change(box(), { target: { value: "next question" } });
    expect(box().disabled).toBe(false);
    const send = screen.getByTestId("composer-send");
    expect(send.disabled).toBe(true);
    const tooltip = screen.getByTestId("composer-send-blocked");
    expect(tooltip.textContent).toBe(REASON);
    expect(send.getAttribute("aria-describedby")).toBe(tooltip.id);

    fireEvent.keyDown(box(), { key: "Enter" });
    expect(onSend).not.toHaveBeenCalled();
    expect(box().value).toBe("next question");

    fireEvent.click(screen.getByTestId("composer-stop"));
    expect(onStop).toHaveBeenCalledTimes(1);
  });

  it("still runs a command typed in full", () => {
    const onCommand = vi.fn();
    render(
      <QuestionInput
        draftKey="A"
        onSend={vi.fn()}
        commands={commandsFor(COMMAND_SCOPES.CONVERSATION)}
        onCommand={onCommand}
        sendBlockedReason={REASON}
      />
    );
    fireEvent.change(box(), { target: { value: "/permissions" } });
    fireEvent.keyDown(box(), { key: "Enter" });
    expect(onCommand).toHaveBeenCalledWith({ name: "permissions", arg: null });
  });

  it("has no tooltip when nothing waits", () => {
    render(<QuestionInput draftKey="A" onSend={vi.fn()} />);
    expect(screen.queryByTestId("composer-send-blocked")).toBeNull();
  });
});
