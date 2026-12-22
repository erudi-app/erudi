// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent } from "@testing-library/react";
import QueuedMessage from "./QueuedMessage";

const renderMessage = (props = {}) => {
  const onPullBack = vi.fn();
  const view = render(
    <QueuedMessage
      text="And in Spain?"
      images={[]}
      attachmentNames={[]}
      bubbleClassName="bubble"
      onPullBack={onPullBack}
      {...props}
    />
  );
  return { onPullBack, ...view };
};

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("QueuedMessage", () => {
  it("is a control named by its own text and described as queued", () => {
    renderMessage();
    const bubble = screen.getByRole("button", { name: "And in Spain?" });
    expect(bubble.getAttribute("aria-label")).toBeNull();
    expect(bubble.getAttribute("aria-describedby")).toBeTruthy();
    const description = document.getElementById(bubble.getAttribute("aria-describedby"));
    expect(description.textContent).toContain("Queued");
    expect(description.textContent).toContain("Click it or press Enter to edit it.");
    expect(bubble.className).toContain("opacity-60");
  });

  it("is pulled back by a click on the bubble, never by one beside it on the row", () => {
    const { onPullBack, container } = renderMessage();
    fireEvent.click(container.firstChild);
    expect(onPullBack).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText("And in Spain?"));
    expect(onPullBack).toHaveBeenCalledTimes(1);
  });

  it("lets the text be selected: a drag or a selection pulls nothing back", () => {
    const { onPullBack } = renderMessage();
    const bubble = screen.getByRole("button", { name: "And in Spain?" });
    fireEvent.mouseDown(bubble, { clientX: 10, clientY: 10 });
    fireEvent.click(bubble, { clientX: 60, clientY: 12 });
    expect(onPullBack).not.toHaveBeenCalled();

    vi.spyOn(window, "getSelection").mockReturnValue({ toString: () => "Spain" });
    fireEvent.mouseDown(bubble, { clientX: 10, clientY: 10 });
    fireEvent.click(bubble, { clientX: 10, clientY: 10 });
    expect(onPullBack).not.toHaveBeenCalled();
  });

  it("is pulled back from the keyboard with Enter or Space", () => {
    const { onPullBack } = renderMessage();
    const bubble = screen.getByRole("button", { name: "And in Spain?" });
    expect(bubble.tabIndex).toBe(0);
    fireEvent.keyDown(bubble, { key: "Enter" });
    fireEvent.keyDown(bubble, { key: " " });
    expect(onPullBack).toHaveBeenCalledTimes(2);
  });

  it("names its mirror row for the end-to-end suite", () => {
    renderMessage({ queueId: "0b6f1c2e-5a7d-4e8f-9a1b-2c3d4e5f6a7b" });
    expect(screen.getByTestId("queued-message").getAttribute("data-queue-id")).toBe(
      "0b6f1c2e-5a7d-4e8f-9a1b-2c3d4e5f6a7b"
    );
  });

  it("shows its images and documents inside the bubble", () => {
    renderMessage({ text: "", images: ["data:image/png;base64,AA"], attachmentNames: ["a.pdf"] });
    const bubble = screen.getByRole("button");
    expect(bubble.querySelector("img")).toBeTruthy();
    expect(bubble.textContent).toContain("a.pdf");
  });
});
