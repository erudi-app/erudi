// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, afterEach, vi } from "vitest";
import { render, cleanup, screen, fireEvent } from "@testing-library/react";

import ConfirmationModal from "./ConfirmationModal.jsx";

afterEach(cleanup);

const setup = (overrides = {}) => {
  const props = {
    text: "Gemma 4B",
    isOpen: true,
    onConfirm: vi.fn(),
    onCancel: vi.fn(),
    ...overrides,
  };
  const utils = render(<ConfirmationModal {...props} />);
  return { props, ...utils };
};

describe("ConfirmationModal (download confirmation)", () => {
  it("renders nothing when closed", () => {
    setup({ isOpen: false });
    expect(screen.queryByText("Download")).toBeNull();
  });

  it("asks about the exact model name", () => {
    setup();
    expect(screen.getByText("Gemma 4B")).toBeTruthy();
    expect(screen.getByText(/Are you sure you want to download/)).toBeTruthy();
    expect(screen.getByText(/installed locally on your system/)).toBeTruthy();
  });

  it("Download fires onConfirm only", () => {
    const { props } = setup();
    fireEvent.click(screen.getByText("Download"));

    expect(props.onConfirm).toHaveBeenCalledTimes(1);
    expect(props.onCancel).not.toHaveBeenCalled();
  });

  it("Cancel fires onCancel only", () => {
    const { props } = setup();
    fireEvent.click(screen.getByText("Cancel"));

    expect(props.onCancel).toHaveBeenCalledTimes(1);
    expect(props.onConfirm).not.toHaveBeenCalled();
  });
});

describe("ConfirmationModal for a model too big for this computer", () => {
  const tooBig = { needsGb: 32.2, memoryGb: 16, graphicsCard: false, alternative: "Qwen3.5 9B" };
  const text = () => screen.getByRole("dialog").textContent;

  it("states the memory needed against the computer's, the risk, and what to take instead", () => {
    setup({ tooBig });
    expect(
      screen.getByRole("dialog", { name: "Gemma 4B is too big for your computer" })
    ).toBeTruthy();
    expect(text()).toContain("needs about 32.2 GB of memory, and your computer has 16 GB");
    expect(text()).toContain("slow your computer down heavily, or even crash Erudi or other");
    expect(text()).toContain("we recommend Qwen3.5 9B instead");
  });

  it("speaks of the graphics card where the model runs in its memory", () => {
    setup({ tooBig: { ...tooBig, memoryGb: 8, graphicsCard: true } });
    expect(text()).toContain("your graphics card has 8 GB");
  });

  it("names neither a memory nor a model it does not know", () => {
    setup({ tooBig: { needsGb: 32.2, memoryGb: null } });
    expect(text()).toContain("more than your computer can comfortably give it");
    expect(text()).toContain("You can download it anyway.");
    expect(text()).not.toContain("we recommend");
  });

  it("puts the focus on Cancel, and still lets the user download", () => {
    const { props } = setup({ tooBig });
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Cancel" }));
    fireEvent.click(screen.getByRole("button", { name: "Download anyway" }));
    expect(props.onConfirm).toHaveBeenCalledTimes(1);
  });
});
