// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent } from "@testing-library/react";

// While this conversation answers, the send button is a square Stop; Enter
// still sends (it queues), and the square stays the only button even with
// text typed.

import QuestionInput from "./QuestionInput.jsx";
import { resetComposerDrafts } from "../shared/composerDrafts";

const box = () => screen.getByRole("textbox");
const STOP = "Stop — keep the answer";

beforeEach(() => resetComposerDrafts());
afterEach(cleanup);

describe("QuestionInput stop mode", () => {
  it("shows the normal send button when nothing answers", () => {
    render(<QuestionInput draftKey="A" onSend={vi.fn()} onStop={vi.fn()} answering={false} />);
    expect(screen.queryByRole("button", { name: STOP })).toBeNull();
    expect(screen.getByRole("button", { name: "Send" })).toBeTruthy();
  });

  it("shows a square Stop, enabled with an empty composer, and a click stops without sending", () => {
    const onSend = vi.fn();
    const onStop = vi.fn();
    render(<QuestionInput draftKey="A" onSend={onSend} onStop={onStop} answering />);
    const stop = screen.getByRole("button", { name: STOP });
    expect(stop.disabled).toBe(false);
    expect(stop.title).toBe(STOP);
    expect(screen.queryByRole("button", { name: "Send" })).toBeNull();
    fireEvent.click(stop);
    expect(onStop).toHaveBeenCalledTimes(1);
    expect(onSend).not.toHaveBeenCalled();
  });

  it("stays the only button with text typed, and a click does not send the text", () => {
    const onSend = vi.fn();
    const onStop = vi.fn();
    render(<QuestionInput draftKey="A" onSend={onSend} onStop={onStop} answering />);
    fireEvent.change(box(), { target: { value: "next question" } });
    expect(screen.queryByRole("button", { name: "Send" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: STOP }));
    expect(onStop).toHaveBeenCalledTimes(1);
    expect(onSend).not.toHaveBeenCalled();
    expect(box().value).toBe("next question");
  });

  it("names the box, Send and Stop for the end-to-end suite", () => {
    const { rerender } = render(
      <QuestionInput draftKey="A" onSend={vi.fn()} onStop={vi.fn()} answering={false} />
    );
    expect(screen.getByTestId("composer-input")).toBe(box());
    expect(screen.getByTestId("composer-send")).toBe(screen.getByRole("button", { name: "Send" }));
    expect(screen.queryByTestId("composer-stop")).toBeNull();
    rerender(<QuestionInput draftKey="A" onSend={vi.fn()} onStop={vi.fn()} answering />);
    expect(screen.getByTestId("composer-stop")).toBe(screen.getByRole("button", { name: STOP }));
    expect(screen.queryByTestId("composer-send")).toBeNull();
  });

  it("Enter still sends while answering (it queues)", () => {
    const onSend = vi.fn();
    render(<QuestionInput draftKey="A" onSend={onSend} onStop={vi.fn()} answering />);
    fireEvent.change(box(), { target: { value: "queued one" } });
    fireEvent.keyDown(box(), { key: "Enter" });
    expect(onSend).toHaveBeenCalledWith("queued one", [], [], []);
  });
});
