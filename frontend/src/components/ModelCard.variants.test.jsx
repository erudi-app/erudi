// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, afterEach, beforeEach } from "vitest";
import { render, screen, cleanup, fireEvent } from "@testing-library/react";

// Card variants beyond the basic local actions: the "add" tile, the base-card
// download flow through the download modal, hardware gating, the orphaned KB
// assistant (weights missing -> Chat blocked, re-bind picker) and the
// metadata branches per card type, the very small model note (#381) and the
// weights missing badge beside a long name.

const { openMock } = vi.hoisted(() => ({ openMock: vi.fn() }));
vi.mock("../contexts/DownloadModalContext", () => ({
  useDownloadModal: () => ({ open: openMock }),
}));

import ModelCard from "./ModelCard.jsx";

const baseModel = {
  name: "Llama 3.1 8B Instruct",
  size: "4.9 GB",
  downloads: "1.2M",
  likes: "3400",
  author: "meta-llama",
  library: "transformers",
};

const orphanAssistant = {
  id: 12,
  name: "Support Assistant",
  kb_id: 3,
  weights_available: false,
  link: "org/base-model",
};

afterEach(() => {
  cleanup();
});
beforeEach(() => {
  openMock.mockReset();
});

describe("ModelCard add tile", () => {
  it("invokes onDownload directly when clicked", () => {
    const onDownload = vi.fn();
    render(<ModelCard model={{ name: "unused" }} type="add" onDownload={onDownload} />);

    // The add tile has no model actions, just the invite text.
    fireEvent.click(screen.getByText("Add New Model").closest("div"));
    expect(onDownload).not.toHaveBeenCalled(); // model provided -> goes through the modal
    expect(openMock).toHaveBeenCalledTimes(1);
  });

  it("falls back to onDownload when no model is given", () => {
    const onDownload = vi.fn();
    render(<ModelCard model={undefined} type="add" onDownload={onDownload} />);

    fireEvent.click(screen.getByText("Add New Model").closest("div"));
    expect(onDownload).toHaveBeenCalledTimes(1);
    expect(openMock).not.toHaveBeenCalled();
  });
});

describe("ModelCard base card", () => {
  it("shows remote metadata and the tested-team badge", () => {
    render(<ModelCard model={baseModel} type="base" />);

    expect(screen.getByText("Size: 4.9 GB")).toBeTruthy();
    expect(screen.getByText("Downloads: 1.2M")).toBeTruthy();
    expect(screen.getByText("Likes: 3400")).toBeTruthy();
    expect(screen.getByText("Author: meta-llama")).toBeTruthy();
    expect(screen.getByText("Library: transformers")).toBeTruthy();
    expect(screen.getByTitle(/Tested by the Erudi team/)).toBeTruthy();
  });

  it("hides Unknown metadata fields", () => {
    render(
      <ModelCard
        model={{ name: "Mystery", size: "1 GB", downloads: "Unknown", author: "Unknown" }}
        type="base"
      />
    );

    expect(screen.queryByText(/Downloads:/)).toBeNull();
    expect(screen.queryByText(/Author:/)).toBeNull();
    expect(screen.queryByTitle(/Tested by the Erudi team/)).toBeNull();
  });

  it("fires onDownload for a runnable model and blocks an unrunnable one", () => {
    const onDownload = vi.fn();
    const { unmount } = render(
      <ModelCard model={{ ...baseModel, runnable: true }} type="base" onDownload={onDownload} />
    );
    fireEvent.click(screen.getByTitle("Download"));
    expect(onDownload).toHaveBeenCalledWith({ ...baseModel, runnable: true });
    unmount();

    onDownload.mockReset();
    render(
      <ModelCard model={{ ...baseModel, runnable: false }} type="base" onDownload={onDownload} />
    );
    expect(screen.getByText("Unavailable on your hardware")).toBeTruthy();
    const blocked = screen.getByTitle("Unavailable on your hardware", { selector: "button" });
    expect(blocked.disabled).toBe(true);
    fireEvent.click(blocked);
    expect(onDownload).not.toHaveBeenCalled();
  });
});

describe("ModelCard local card", () => {
  it("shows local metadata and calls onDelete / onChat / onKnowledgeBase / onInfo", () => {
    const onDelete = vi.fn();
    const onChat = vi.fn();
    const onKnowledgeBase = vi.fn();
    const onInfo = vi.fn();
    const model = {
      id: 1,
      name: "Local Model",
      size: "1 GB",
      parameters: "1B",
      lastUpdate: "2026-01-01",
    };
    render(
      <ModelCard
        model={model}
        type="local"
        onDelete={onDelete}
        onChat={onChat}
        onKnowledgeBase={onKnowledgeBase}
        onInfo={onInfo}
      />
    );

    expect(screen.getByText("Size: 1 GB")).toBeTruthy();
    expect(screen.getByText("Parameters: 1B")).toBeTruthy();
    expect(screen.getByText("Last update: 2026-01-01")).toBeTruthy();

    fireEvent.click(screen.getByTitle("Delete model"));
    expect(onDelete).toHaveBeenCalledWith(model);
    fireEvent.click(screen.getByTitle("Chat"));
    expect(onChat).toHaveBeenCalledWith(model);
    fireEvent.click(screen.getByTitle("Knowledge bases"));
    expect(onKnowledgeBase).toHaveBeenCalledWith(model);
    fireEvent.click(screen.getByTitle("Info"));
    expect(onInfo).toHaveBeenCalledTimes(1);
    expect(onInfo).toHaveBeenCalledWith(model);
  });

  it("shows each known detail on its own, and no line for an unknown one", () => {
    // A model downloaded from the search: its count is known, its last
    // update is not (the search hit carries none).
    render(
      <ModelCard
        model={{ id: 2, name: "Searched", size: "3 GB", parameters: "3.8B", lastUpdate: "Unknown" }}
        type="local"
      />
    );

    expect(screen.getByText("Parameters: 3.8B")).toBeTruthy();
    expect(screen.queryByText(/^Last update:/)).toBeNull();
  });

  it("describes a healthy assistant as using its base model's weights", () => {
    render(
      <ModelCard
        model={{
          id: 2,
          name: "Helper",
          kb_id: 1,
          weights_available: true,
          publishedAt: "2026-03-04T10:00:00+00:00",
        }}
        type="local"
        baseModelName="Qwen3 0.6B"
      />
    );

    expect(screen.getByText("Uses the weights of Qwen3 0.6B")).toBeTruthy();
    expect(screen.queryByText(/Size:/)).toBeNull();
    // The publication date is the base model's, not the assistant's.
    expect(screen.queryByText(/Published/)).toBeNull();
  });
});

describe("ModelCard orphaned assistant (#225/#208)", () => {
  it("blocks Chat and flags the missing weights", () => {
    const onChat = vi.fn();
    render(<ModelCard model={orphanAssistant} type="local" onChat={onChat} />);

    expect(screen.getByText("Weights missing")).toBeTruthy();
    expect(screen.getByText("Model weights missing")).toBeTruthy();

    const chatButton = screen.getByTitle("Model weights missing - re-bind to chat");
    expect(chatButton.disabled).toBe(true);
    fireEvent.click(chatButton);
    expect(onChat).not.toHaveBeenCalled();
  });

  it("explains when no installed base model is available to re-bind to", () => {
    render(<ModelCard model={orphanAssistant} type="local" rebindTargets={[]} />);

    fireEvent.click(screen.getByTitle("Re-bind to another installed model"));
    expect(screen.getByText("No installed base model available")).toBeTruthy();
  });
});

describe("ModelCard publication date (#561)", () => {
  it("shows the month and year on an installed card", () => {
    render(
      <ModelCard
        model={{ id: 1, name: "Local Model", publishedAt: "2026-03-04T10:00:00+00:00" }}
        type="local"
      />
    );
    expect(screen.getByText("Published March 2026")).toBeTruthy();
  });
});

const LONG_NAME =
  "Qwen2.5-Coder-32B-Instruct-Abliterated-Distilled-Reasoning-Edition-GGUF-Q4_K_M-Extra-Long";

describe("weights missing badge beside a long model name", () => {
  it("cuts the title with an ellipsis, exposes the full name on hover and keeps the badge beside it", () => {
    render(<ModelCard model={{ id: 3, name: LONG_NAME, weights_available: false }} type="local" />);
    const title = screen.getByRole("heading", { level: 3 });
    expect(title.textContent).toBe(LONG_NAME);
    expect(title.getAttribute("title")).toBe(LONG_NAME);
    expect(title.className).toContain("truncate");
    expect(title.className).toContain("min-w-0");
    const badge = screen.getByText("Weights missing");
    expect(badge.className).toContain("flex-shrink-0");
    // The title sits in its own block; the badge is a sibling of that block.
    expect(badge.parentElement).toBe(title.parentElement.parentElement);
  });
});

// Very small models (#381): the card says on its face that tool use,
// knowledge-base search and multi-step reasoning are unreliable. Which sizes
// count is isVerySmallModel's table (utils/modelCapabilities.test.js); the
// card only shows or hides the note.
describe("ModelCard very small model note (#381)", () => {
  const sized = (parameters) => ({ id: 7, name: "Qwen3", size: "0.5 GB", parameters });

  it("shows the note for an installed 0.6B model", () => {
    render(<ModelCard model={sized("0.6B")} type="local" />);
    const note = screen.getByTestId("small-model-note");
    expect(note.textContent).toMatch(/Very small model/);
    expect(note.textContent).toMatch(/tool use, knowledge-base search and multi-step reasoning/);
    expect(note.textContent).toMatch(/below ~4B/);
  });

  it("does not show the note for a 4B model", () => {
    render(<ModelCard model={sized("4B")} type="local" />);
    expect(screen.queryByTestId("small-model-note")).toBeNull();
  });

  it("also flags a very small model on the base (catalog) variant", () => {
    render(<ModelCard model={sized("0.6B")} type="base" />);
    expect(screen.getByTestId("small-model-note")).toBeTruthy();
  });
});
