// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, afterEach } from "vitest";
import { render, screen, cleanup } from "@testing-library/react";
import FitGauge, { FitDot } from "./FitGauge";

const range = { min: 2, max: 8 };

afterEach(cleanup);

describe("FitGauge", () => {
  // The tiers themselves are utils/hardwareFit.test.js's (fitForModel); the
  // gauge names each one and draws the ceiling tick.
  it("names each fit tier, with the estimated footprint and the ceiling tick", () => {
    const { container, rerender } = render(<FitGauge paramSize={4} quantized range={range} />);
    expect(screen.getByText("Ideal fit")).toBeTruthy();
    expect(screen.getByText("~2.4 GB")).toBeTruthy(); // 4B quantized × 0.6 GB/B
    expect(container.querySelector(".bg-white\\/40").style.left).toBe("50%");

    rerender(<FitGauge paramSize={1} range={range} />);
    expect(screen.getByText("Runs easily")).toBeTruthy();
    rerender(<FitGauge paramSize={12} range={range} />);
    expect(screen.getByText("Tight fit")).toBeTruthy();
    rerender(<FitGauge paramSize={20} range={range} />);
    expect(screen.getByText("Needs more memory")).toBeTruthy();
  });

  it("doubles the footprint estimate for non-quantized models", () => {
    render(<FitGauge paramSize={4} quantized={false} range={range} />);
    // Sizes go through the locale-aware formatter (#385), which drops a
    // trailing ".0" the way Intl does — "8 GB", not "8.0 GB".
    expect(screen.getByText("~8 GB")).toBeTruthy();
  });

  it("renders the neutral state when no benchmark window is known", () => {
    const { container } = render(<FitGauge paramSize={4} range={null} />);
    expect(screen.getByText("Fit unknown")).toBeTruthy();
    // No ceiling tick without a known window.
    expect(container.querySelectorAll(".bg-white\\/40").length).toBe(0);
  });

  it("hides the label row when showLabel is off", () => {
    render(<FitGauge paramSize={4} range={range} showLabel={false} />);
    expect(screen.queryByText("Ideal fit")).toBeNull();
  });

  // The card face showed the estimate ("~2.3 GB" for a 3B model) while the
  // info modal and the installed card showed the measured 3.1 GB (#397): the
  // gauge now renders the real size when it is known and derives its verdict
  // and fill from that same number.
  it("shows the measured size, without the estimate marker, and judges fit from it", () => {
    const window = { min: 2, max: 4 };
    const { container } = render(
      <FitGauge paramSize={3} quantized sizeBytes={3_100_000_000} range={window} />
    );
    expect(screen.getByText("3.1 GB")).toBeTruthy();
    expect(screen.queryByText("~1.8 GB")).toBeNull();
    // 3.1 GB of 4-bit weights is a 5.2B-class model: tight for a 2-4B window,
    // where the 3B parameter count alone would have read "Ideal fit".
    expect(screen.getByText("Tight fit")).toBeTruthy();
    const fill = container.querySelector(".transition-\\[width\\]");
    expect(fill.style.width).toBe("65%"); // 3.1 / 0.6 / (4 * 2)
  });
});

describe("FitDot", () => {
  it("labels a known fit, and an unknown one with a dimmed dot", () => {
    const { rerender } = render(<FitDot paramSize={4} range={range} />);
    expect(screen.getByLabelText("Ideal fit").style.opacity).toBe("1");
    rerender(<FitDot paramSize={4} range={null} />);
    expect(screen.getByLabelText("Fit unknown").style.opacity).toBe("0.4");
  });
});
