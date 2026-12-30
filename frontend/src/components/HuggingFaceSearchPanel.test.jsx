// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, fireEvent, waitFor, cleanup, act } from "@testing-library/react";
import "@testing-library/jest-dom/vitest";

vi.mock("../services/api/client", () => {
  const apiClient = { get: vi.fn() };
  return { apiClient, default: apiClient };
});
vi.mock("../utils/logger", () => ({
  createLogger: () => ({ error: vi.fn(), warn: vi.fn(), info: vi.fn(), debug: vi.fn() }),
}));
// Stub the card so result ordering and forwarded props stay assertable without
// pulling the full card UI into this suite.
const seenCardProps = vi.hoisted(() => []);
vi.mock("./ExploreModelCard", () => ({
  default: (props) => {
    seenCardProps.push(props);
    return <div data-testid="model-card">{props.model.name}</div>;
  },
}));

import apiClient from "../services/api/client";
import HuggingFaceSearchPanel from "./HuggingFaceSearchPanel";

const RANGE = { min: 4, max: 8 };

const hit = (overrides = {}) => ({
  name: "some-model",
  link: `hf/${overrides.name || "some-model"}`,
  category: "text",
  param_size: 7,
  quantized: true,
  gated: false,
  downloads: 100,
  likes: 10,
  pipeline_tag: "text-generation",
  ...overrides,
});
const FIXTURES = [
  // Input order is deliberately the reverse of the expected fit ranking.
  hit({ name: "big-base", param_size: 30, downloads: 5000, likes: 1 }),
  hit({ name: "tiny-base", param_size: 0.5, downloads: 900, likes: 2 }),
  hit({ name: "llama-3b-chat", param_size: 3, downloads: 50, likes: 99 }),
  hit({ name: "qwen-7b-instruct", param_size: 7, downloads: 200, likes: 40 }),
];

const official = (name, release_date, param_size = 7) => ({
  id: name,
  name,
  param_size,
  catalog_facts: { release_date },
});
const DOMAINS = [
  {
    category: "general",
    label: "General",
    models: [
      official("Old", "2025-01-01T00:00:00Z"),
      official("Too big", "2026-12-01T00:00:00Z", 70),
      official("New", "2026-06-01T00:00:00Z"),
      official("Older", "2024-06-01T00:00:00Z"),
      official("Oldest", "2023-06-01T00:00:00Z"),
    ],
  },
  { category: "code", label: "Code", models: [official("Coder", "2026-01-01T00:00:00Z")] },
];

const setup = (props = {}) =>
  render(
    <HuggingFaceSearchPanel
      range={RANGE}
      domains={DOMAINS}
      onDownload={vi.fn()}
      onInfo={vi.fn()}
      isInstalled={() => false}
      {...props}
    >
      <p>models of the moment</p>
    </HuggingFaceSearchPanel>
  );

const input = () => screen.getByRole("textbox", { name: "Search Hugging Face" });
const button = (name) => screen.getByRole("button", { name });
const names = () => screen.queryAllByTestId("model-card").map((el) => el.textContent);
const moment = () => screen.queryByText("models of the moment");

async function search(term) {
  fireEvent.change(input(), { target: { value: term } });
  fireEvent.click(button("Search"));
  await waitFor(() =>
    expect(screen.queryByText(/searching hugging face for/)).not.toBeInTheDocument()
  );
}

let onLineSpy;

beforeEach(() => {
  apiClient.get.mockReset();
  onLineSpy = vi.spyOn(window.navigator, "onLine", "get").mockReturnValue(true);
});

afterEach(() => {
  cleanup();
  onLineSpy.mockRestore();
});

describe("HuggingFaceSearchPanel search", () => {
  it("shows its children until something is searched, and searches no blank query", () => {
    setup();
    expect(moment()).toBeInTheDocument();
    expect(button("Search")).toBeDisabled();
    fireEvent.change(input(), { target: { value: "   " } });
    fireEvent.keyDown(input(), { key: "Enter" });
    expect(apiClient.get).not.toHaveBeenCalled();
  });

  it("asks for the URL-encoded query on Enter, but not on the Enter of an input method", async () => {
    apiClient.get.mockResolvedValueOnce([]);
    setup();
    fireEvent.change(input(), { target: { value: "qwen coder" } });
    fireEvent.keyDown(input(), { key: "Enter", isComposing: true });
    expect(apiClient.get).not.toHaveBeenCalled();
    fireEvent.keyDown(input(), { key: "Enter" });
    await waitFor(() =>
      expect(apiClient.get).toHaveBeenCalledWith("/llms/search/huggingface?q=qwen%20coder")
    );
  });

  it("shows the results in place of its children, what runs here first, until cleared", async () => {
    apiClient.get.mockResolvedValueOnce(FIXTURES);
    setup();
    await search("qwen");
    expect(
      screen.getByText("4 results for “qwen”, those that run on your computer first")
    ).toBeInTheDocument();
    expect(names()).toEqual(["qwen-7b-instruct", "llama-3b-chat", "tiny-base", "big-base"]);
    expect(moment()).toBeNull();

    fireEvent.click(button("Clear search"));
    expect(names()).toEqual([]);
    expect(moment()).toBeInTheDocument();
    expect(input()).toHaveValue("");
    expect(input()).toHaveFocus();
  });

  it("keeps what runs here first whatever the sort", async () => {
    apiClient.get.mockResolvedValueOnce(FIXTURES);
    setup();
    await search("qwen");
    const sort = screen.getByRole("combobox", { name: "Sort the results" });
    const sorted = (value) => {
      fireEvent.change(sort, { target: { value } });
      return names();
    };
    // big-base has the most downloads and is the largest, and does not run.
    expect(sorted("downloads")).toEqual([
      "tiny-base",
      "qwen-7b-instruct",
      "llama-3b-chat",
      "big-base",
    ]);
    expect(sorted("likes")).toEqual(["llama-3b-chat", "qwen-7b-instruct", "tiny-base", "big-base"]);
    expect(sorted("smallest")).toEqual([
      "tiny-base",
      "llama-3b-chat",
      "qwen-7b-instruct",
      "big-base",
    ]);
    expect(sorted("largest")).toEqual([
      "qwen-7b-instruct",
      "llama-3b-chat",
      "tiny-base",
      "big-base",
    ]);
  });

  it("maps search hits to details-modal fields, forwarding range and callbacks", async () => {
    seenCardProps.length = 0;
    const onDownload = vi.fn();
    const onInfo = vi.fn();
    apiClient.get.mockResolvedValueOnce([
      hit({ name: "full", downloads: 1234, likes: 56, gated: true }),
      hit({ name: "bare", param_size: null, downloads: 0, likes: 0, pipeline_tag: null }),
    ]);
    setup({ onDownload, onInfo });
    await search("models");

    const byName = Object.fromEntries(seenCardProps.map((p) => [p.model.name, p]));
    expect(byName.full.model).toMatchObject({
      link: "hf/full",
      runnable: true,
      gated: true,
      parameters: "7B",
      downloads: "1234",
      likes: "56",
      pipeline: "text-generation",
    });
    expect(byName.bare.model).toMatchObject({
      parameters: "Unknown",
      downloads: "Unknown",
      likes: "Unknown",
      pipeline: "Unknown",
    });
    expect(byName.full).toMatchObject({ range: RANGE, onDownload, onInfo });
  });
});

describe("HuggingFaceSearchPanel without results", () => {
  it("gives guidance when nothing matched, which is no error", async () => {
    apiClient.get.mockResolvedValueOnce([]);
    setup();
    await search("unobtainium");
    expect(screen.getByText(/Nothing runnable matched “unobtainium”/)).toBeInTheDocument();
    fireEvent.click(button("Clear search"));
    expect(moment()).toBeInTheDocument();
  });

  it("says Hugging Face was out of reach when the request fails, not that nothing matched", async () => {
    apiClient.get.mockRejectedValueOnce(new Error("HTTP 502"));
    setup();
    await search("qwen");
    expect(
      screen.getByText("Search couldn’t reach Hugging Face. Check your connection and try again.")
    ).toBeInTheDocument();
    expect(screen.queryByText(/Nothing runnable matched/)).not.toBeInTheDocument();
  });

  it("says it is offline without firing a request", async () => {
    onLineSpy.mockReturnValue(false);
    setup();
    await search("qwen");
    expect(screen.getByText("No internet connection for the moment.")).toBeInTheDocument();
    expect(apiClient.get).not.toHaveBeenCalled();
  });
});

describe("HuggingFaceSearchPanel while a search runs", () => {
  const pending = () => {
    let answer;
    apiClient.get.mockReturnValueOnce(new Promise((resolve) => (answer = resolve)));
    setup();
    fireEvent.change(input(), { target: { value: "qwen" } });
    fireEvent.click(button("Search"));
    return (hits) => act(async () => answer(hits));
  };

  it("says so and takes no second search", async () => {
    const answer = pending();
    expect(screen.getByText(/searching hugging face for “qwen”/)).toBeInTheDocument();
    expect(button("Searching…")).toBeDisabled();
    fireEvent.keyDown(input(), { key: "Enter" });
    expect(apiClient.get).toHaveBeenCalledTimes(1);
    await answer(FIXTURES);
    expect(names()).toHaveLength(4);
  });

  it("drops the answer of a search closed meanwhile", async () => {
    const answer = pending();
    fireEvent.click(button("Clear search"));
    await answer(FIXTURES);
    expect(names()).toEqual([]);
    expect(moment()).toBeInTheDocument();
  });

  it("drops the answer of a search a domain replaced", async () => {
    const answer = pending();
    fireEvent.click(button(/^Code/));
    await answer(FIXTURES);
    expect(names()).toEqual(["Coder"]);
  });
});

describe("HuggingFaceSearchPanel domains", () => {
  it("shows a domain's official models, what runs here first then the newest, four a page", () => {
    setup();
    const chip = button(/^General\s*5$/);
    expect(chip).toHaveAttribute("aria-pressed", "false");
    fireEvent.click(chip);
    expect(chip).toHaveAttribute("aria-pressed", "true");
    expect(
      screen.getByText("5 models in “General”, those that run on your computer first")
    ).toBeInTheDocument();
    expect(names()).toEqual(["New", "Old", "Older", "Oldest"]);
    expect(moment()).toBeNull();
    fireEvent.click(button("Next"));
    expect(names()).toEqual(["Too big"]);
    expect(apiClient.get).not.toHaveBeenCalled();
  });

  it("starts another domain from its first page, and closes on its button or its chip", () => {
    setup();
    fireEvent.click(button(/^General/));
    fireEvent.click(button("Next"));
    fireEvent.click(button(/^Code/));
    expect(names()).toEqual(["Coder"]);
    fireEvent.click(button("Close this domain"));
    expect(moment()).toBeInTheDocument();
    fireEvent.click(button(/^Code/));
    fireEvent.click(button(/^Code/));
    expect(moment()).toBeInTheDocument();
  });

  it("shows no chip without a catalog", () => {
    setup({ domains: [] });
    expect(screen.queryByText("by domain")).toBeNull();
  });
});
