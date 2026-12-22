// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent } from "@testing-library/react";
import HardwareLoadingPopup from "./LoadingPopup";

afterEach(cleanup);

describe("HardwareLoadingPopup", () => {
  it("renders nothing when hidden", () => {
    const { container } = render(<HardwareLoadingPopup show={false} loading />);
    expect(container.innerHTML).toBe("");
  });

  it("reports the evaluation as in progress while loading, then complete", () => {
    const { rerender } = render(<HardwareLoadingPopup show loading />);
    expect(screen.getByText("Evaluating Hardware")).toBeTruthy();
    expect(screen.getByText(/Loading\.\.\./)).toBeTruthy();
    rerender(<HardwareLoadingPopup show loading={false} />);
    expect(screen.getByText(/Complete/)).toBeTruthy();
    expect(screen.queryByText(/Loading\.\.\./)).toBeNull();
  });

  it("closes from both the header icon and the footer button", () => {
    const onClose = vi.fn();
    render(<HardwareLoadingPopup show loading onClose={onClose} />);
    const headerClose = screen.getAllByRole("button", { name: "Close" })[0];
    expect(screen.getAllByRole("button", { name: "Close" })).toHaveLength(2);
    fireEvent.click(screen.getByText("Close"));
    fireEvent.click(headerClose);
    expect(onClose).toHaveBeenCalledTimes(2);
  });
});
