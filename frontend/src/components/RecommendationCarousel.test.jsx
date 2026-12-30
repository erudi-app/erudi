// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, afterEach } from "vitest";
import { render, screen, cleanup } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import RecommendationCarousel from "./RecommendationCarousel";

const RANGE = { min: 5, max: 10 };
const model = (id, name) => ({
  id,
  name,
  category: "vision",
  param_size: 9,
  artifact_size_bytes: 6_000_000_000,
  publishedAt: "2026-02-27T00:00:00+00:00",
  generation_hints: { supports_thinking: true, supports_tools: true },
  catalog_facts: { family: "Qwen", multimodal: true },
});
const MODELS = [model(1, "Alpha"), model(2, "Beta"), model(3, "Gamma")];

const ui = (models) => (
  <RecommendationCarousel models={models} range={RANGE} onDownload={vi.fn()} onInfo={vi.fn()} />
);
const card = () => screen.getByRole("heading", { level: 3 }).textContent;
const tab = (name) => screen.getByRole("tab", { name });

afterEach(cleanup);

describe("RecommendationCarousel", () => {
  it("shows the first model, says what it is and that it runs here", () => {
    render(ui(MODELS));
    expect(card()).toBe("Alpha");
    expect(
      screen.getByText("Qwen · February 2026 · 6 GB · runs comfortably on your computer")
    ).toBeTruthy();
    expect(screen.getByText("Text · Images · Tools · Reasoning")).toBeTruthy();
    expect(screen.getAllByRole("tab").map((el) => el.textContent)).toEqual([
      "1. Alpha",
      "2. Beta",
      "3. Gamma",
    ]);
  });

  it("moves with the pager, which stops at each end without losing the focus", async () => {
    const user = userEvent.setup();
    render(ui(MODELS));
    const next = screen.getByRole("button", { name: "Next" });
    await user.click(screen.getByRole("button", { name: "Previous" }));
    expect(card()).toBe("Alpha");
    await user.click(next);
    await user.click(next);
    await user.click(next);
    expect(card()).toBe("Gamma");
    expect(screen.getByText("3 / 3")).toBeTruthy();
    expect(next.getAttribute("aria-disabled")).toBe("true");
    expect(document.activeElement).toBe(next);
  });

  it("moves with the arrows, Home and End on its tabs, a single Tab stop", async () => {
    const user = userEvent.setup();
    render(ui(MODELS));
    await user.click(tab("1. Alpha"));
    await user.keyboard("{ArrowRight}");
    expect(card()).toBe("Beta");
    expect(document.activeElement).toBe(tab("2. Beta"));
    expect(screen.getAllByRole("tab").map((el) => el.tabIndex)).toEqual([-1, 0, -1]);
    expect(screen.getByRole("tabpanel", { name: "2. Beta" })).toBeTruthy();
    await user.keyboard("{End}{ArrowRight}");
    expect(card()).toBe("Alpha");
    await user.keyboard("{ArrowLeft}");
    expect(card()).toBe("Gamma");
    await user.keyboard("{Home}");
    expect(card()).toBe("Alpha");
  });

  it("keeps the model on screen when another one leaves the list", async () => {
    const user = userEvent.setup();
    const { rerender } = render(ui(MODELS));
    await user.click(tab("2. Beta"));
    rerender(ui(MODELS.slice(1)));
    expect(card()).toBe("Beta");
    expect(tab("1. Beta").getAttribute("aria-selected")).toBe("true");
    rerender(ui([MODELS[2]]));
    expect(card()).toBe("Gamma");
    expect(screen.queryByRole("button", { name: "Next" })).toBeNull();
  });

  it("is absent without a recommendation", () => {
    const { container } = render(ui([]));
    expect(container.innerHTML).toBe("");
  });
});
