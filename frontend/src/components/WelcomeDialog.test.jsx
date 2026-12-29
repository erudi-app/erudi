// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor } from "@testing-library/react";

// The first-launch welcome dialog over the home page: asked once, only while
// no model is installed; closing it during the computer's evaluation opens the
// "evaluating" popup instead; a model arriving closes it.

const { getMock } = vi.hoisted(() => ({ getMock: vi.fn() }));
vi.mock("../services/api/client", () => ({ default: { get: getMock } }));
vi.mock("./modals/WelcomeModal", () => ({
  default: ({ isOpen, onClose, loading }) =>
    isOpen ? (
      <button data-loading={String(loading)} onClick={onClose}>
        close-welcome
      </button>
    ) : null,
}));
vi.mock("./LoadingPopup", () => ({
  default: ({ show, onClose }) => (show ? <button onClick={onClose}>close-loading</button> : null),
}));

import WelcomeDialog from "./WelcomeDialog";

const HARDWARE = { backend_type: "mlx", global_inference_score: 80 };

beforeEach(() => {
  getMock.mockReset();
});
afterEach(cleanup);

describe("WelcomeDialog", () => {
  it("asks nothing while the home page has a model", () => {
    render(<WelcomeDialog active={false} />);
    expect(getMock).not.toHaveBeenCalled();
  });

  it("stays closed when the dialog was shown before", async () => {
    getMock.mockResolvedValue({ has_already_displayed: true });
    render(<WelcomeDialog active />);
    await waitFor(() => expect(getMock).toHaveBeenCalledWith("/startup/welcome-popup"));
    expect(screen.queryByText("close-welcome")).toBeNull();
    expect(getMock).not.toHaveBeenCalledWith("/hardware/app_startup");
  });

  it("opens on a first launch, waits for the evaluation before closing, then closes", async () => {
    let evaluate;
    getMock.mockImplementation((path) =>
      path === "/startup/welcome-popup"
        ? Promise.resolve({ has_already_displayed: false })
        : new Promise((resolve) => (evaluate = resolve))
    );
    render(<WelcomeDialog active />);
    const welcome = await screen.findByText("close-welcome");
    expect(welcome.dataset.loading).toBe("true");

    // Closing while the evaluation still runs opens the loading popup instead.
    fireEvent.click(welcome);
    fireEvent.click(await screen.findByText("close-loading"));
    expect(screen.getByText("close-welcome")).toBeTruthy();

    evaluate(HARDWARE);
    await waitFor(() => expect(screen.getByText("close-welcome").dataset.loading).toBe("false"));
    fireEvent.click(screen.getByText("close-welcome"));
    expect(screen.queryByText("close-welcome")).toBeNull();
  });

  it("closes when a model arrives, and asks once only", async () => {
    getMock.mockResolvedValue({ has_already_displayed: false });
    const view = render(<WelcomeDialog active />);
    await screen.findByText("close-welcome");
    view.rerender(<WelcomeDialog active={false} />);
    expect(screen.queryByText("close-welcome")).toBeNull();
    view.rerender(<WelcomeDialog active />);
    const asked = getMock.mock.calls.filter(([path]) => path === "/startup/welcome-popup");
    expect(asked).toHaveLength(1);
  });

  it("still opens when the evaluation fails, with its failure", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    getMock.mockImplementation((path) =>
      path === "/startup/welcome-popup"
        ? Promise.resolve({ has_already_displayed: false })
        : Promise.reject(new Error("down"))
    );
    render(<WelcomeDialog active />);
    await waitFor(() => expect(screen.getByText("close-welcome").dataset.loading).toBe("false"));
  });
});
