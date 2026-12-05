// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act } from "@testing-library/react";

// The fluid Arena (1.4.0): the comparison belongs to the app (leaving the page
// keeps it running), the composer's square and Escape stop it, a prompt sent
// meanwhile waits in the Arena's own queue, the running prompt can be taken
// back, and each panel regenerates its own answer.

const { tracedFetchMock, loggerMock } = vi.hoisted(() => ({
  tracedFetchMock: vi.fn(),
  loggerMock: { log: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() },
}));

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn() },
  apiClient: { get: vi.fn() },
  tracedFetch: tracedFetchMock,
}));
vi.mock("../utils/logger", async (importOriginal) => {
  const mod = await importOriginal();
  return { ...mod, createLogger: () => loggerMock };
});

vi.mock("../components/Sidebar", () => ({ default: () => null }));
vi.mock("../components/GradientBox", () => ({ default: ({ children }) => <div>{children}</div> }));
vi.mock("../components/MarkdownRenderer", () => ({
  default: ({ content }) => <div data-testid="answer">{content}</div>,
}));
vi.mock("../components/modals/CustomizePromptModal", () => ({ default: () => null }));
vi.mock("../components/HeaderBar", () => ({
  default: ({ currentModel, disabled }) => (
    <div data-testid="header" data-disabled={String(Boolean(disabled))}>
      {`panel:${currentModel}`}
    </div>
  ),
}));

import apiClient from "../services/api/client";
import ArenaPage from "./ArenaPage.jsx";
import { getArenaSnapshot, getArenaStatus, resetArenaStore } from "../shared/turns/arenaStore";
import { resetTurnStore } from "../shared/turns/turnStore";
import { resetComposerDrafts } from "../shared/composerDrafts";

const encoder = new TextEncoder();
const MODELS = [
  { id: 1, name: "m1", supports_vision: false },
  { id: 2, name: "m2", supports_vision: false },
];

// Each request gets a stream the test feeds; a pending read rejects on abort.
let streams;
const openStream = (signal) => {
  const queue = [];
  let waiting = null;
  let ended = false;
  const stream = {
    push(text) {
      const chunk = {
        done: false,
        value: encoder.encode(`${JSON.stringify({ t: "answer", text })}\n`),
      };
      if (waiting) {
        const { resolve } = waiting;
        waiting = null;
        resolve(chunk);
      } else queue.push(chunk);
    },
    end() {
      ended = true;
      if (waiting) {
        const { resolve } = waiting;
        waiting = null;
        resolve({ done: true, value: undefined });
      }
    },
  };
  signal?.addEventListener("abort", () => {
    if (waiting) {
      const { reject } = waiting;
      waiting = null;
      reject(Object.assign(new Error("Aborted"), { name: "AbortError" }));
    }
  });
  stream.response = {
    ok: true,
    body: {
      getReader: () => ({
        read: () =>
          new Promise((resolve, reject) => {
            if (signal?.aborted) {
              reject(Object.assign(new Error("Aborted"), { name: "AbortError" }));
            } else if (queue.length) resolve(queue.shift());
            else if (ended) resolve({ done: true, value: undefined });
            else waiting = { resolve, reject };
          }),
      }),
    },
  };
  return stream;
};

const STOP = "Stop — keep the answers";
const box = () => screen.getByRole("textbox");
const sendFromComposer = (text) => {
  fireEvent.change(box(), { target: { value: text } });
  fireEvent.keyDown(box(), { key: "Enter" });
};
const flush = () => act(() => new Promise((r) => setTimeout(r, 60)));

const renderArena = async () => {
  const view = render(<ArenaPage />);
  await screen.findAllByText("panel:m1");
  return view;
};

beforeEach(() => {
  resetTurnStore();
  resetArenaStore();
  resetComposerDrafts();
  vi.clearAllMocks();
  streams = [];
  Element.prototype.scrollTo = () => {};
  apiClient.get.mockImplementation(async (path) => (path === "/llms/local" ? MODELS : {}));
  tracedFetchMock.mockImplementation(async (url, options) => {
    const stream = openStream(options.signal);
    stream.url = String(url);
    stream.body = JSON.parse(options.body);
    stream.signal = options.signal;
    streams.push(stream);
    return stream.response;
  });
});
afterEach(() => {
  cleanup();
  resetArenaStore();
});

describe("the Arena comparison belongs to the app", () => {
  it("keeps running when the page is left, and shows everything written when it comes back", async () => {
    const first = await renderArena();
    sendFromComposer("compare this");
    await waitFor(() => expect(streams).toHaveLength(2));
    act(() => {
      streams[0].push("Hello ");
      streams[1].push("Bonjour ");
    });
    await flush();
    expect(screen.getByText("Hello")).toBeTruthy();

    first.unmount();
    act(() => {
      streams[0].push("world");
      streams[1].push("monde");
    });
    await flush();
    expect(streams.every((s) => !s.signal.aborted)).toBe(true);

    await renderArena();
    expect(screen.getByText("Hello world")).toBeTruthy();
    expect(screen.getByText("Bonjour monde")).toBeTruthy();
    // Still live: the square is there and the rest arrives.
    expect(screen.getByRole("button", { name: STOP })).toBeTruthy();
    act(() => streams[0].push("!"));
    await flush();
    expect(screen.getByText("Hello world!")).toBeTruthy();
    act(() => streams.forEach((s) => s.end()));
    await waitFor(() => expect(screen.queryByRole("button", { name: STOP })).toBeNull());
  });
});

describe("stopping a comparison", () => {
  it("the square stops every panel and keeps what was written", async () => {
    await renderArena();
    sendFromComposer("q");
    await waitFor(() => expect(streams).toHaveLength(2));
    act(() => {
      streams[0].push("part one");
      streams[1].push("part two");
    });
    await flush();
    // The settings are disabled while it runs.
    expect(screen.getAllByTestId("header").every((h) => h.dataset.disabled === "true")).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: STOP }));

    expect(streams.every((s) => s.signal.aborted)).toBe(true);
    await waitFor(() => expect(screen.queryByRole("button", { name: STOP })).toBeNull());
    expect(screen.getByText("part one")).toBeTruthy();
    expect(screen.getByText("part two")).toBeTruthy();
    expect(screen.queryByText(/\[Error\]/)).toBeNull();
    expect(loggerMock.error).not.toHaveBeenCalled();
  });

  it("Escape stops the same way and leaves the typed text alone", async () => {
    await renderArena();
    sendFromComposer("q");
    await waitFor(() => expect(streams).toHaveLength(2));
    fireEvent.change(box(), { target: { value: "still typing" } });

    fireEvent.keyDown(box(), { key: "Escape" });

    expect(streams.every((s) => s.signal.aborted)).toBe(true);
    expect(box().value).toBe("still typing");
  });

  it("there is no separate Stop button any more", async () => {
    await renderArena();
    sendFromComposer("q");
    await waitFor(() => expect(streams).toHaveLength(2));
    expect(screen.queryByLabelText("Stop generation")).toBeNull();
    expect(screen.getAllByRole("button", { name: STOP })).toHaveLength(1);
  });
});

describe("the Arena's own queue", () => {
  it("a prompt sent during a comparison waits, says so, and runs when it ends", async () => {
    await renderArena();
    sendFromComposer("first");
    await waitFor(() => expect(streams).toHaveLength(2));

    sendFromComposer("second");
    expect(
      await screen.findByText("Queued: it will be asked when these answers end.")
    ).toBeTruthy();
    expect(screen.getByText("second")).toBeTruthy();
    expect(streams).toHaveLength(2);

    act(() => streams.forEach((s) => s.end()));
    await waitFor(() => expect(streams).toHaveLength(4));
    expect(streams.slice(2).map((s) => s.body.question)).toEqual(["second", "second"]);
    expect(screen.queryByText("Queued: it will be asked when these answers end.")).toBeNull();
    act(() => streams.slice(2).forEach((s) => s.end()));
  });

  it("stop with prompts queued puts them back in the composer, in order, above the draft", async () => {
    await renderArena();
    sendFromComposer("running");
    await waitFor(() => expect(streams).toHaveLength(2));
    sendFromComposer("queued one");
    sendFromComposer("queued two");
    fireEvent.change(box(), { target: { value: "typed" } });

    fireEvent.click(screen.getByRole("button", { name: STOP }));

    await waitFor(() => expect(box().value).toBe("queued one\n\nqueued two\n\ntyped"));
    await flush();
    expect(streams).toHaveLength(2);
    expect(getArenaSnapshot().queue).toEqual([]);
  });

  it("a queued prompt clicked comes back into the composer", async () => {
    await renderArena();
    sendFromComposer("running");
    await waitFor(() => expect(streams).toHaveLength(2));
    sendFromComposer("edit me");

    fireEvent.click(await screen.findByRole("button", { name: /edit me/ }));

    await waitFor(() => expect(box().value).toBe("edit me"));
    expect(getArenaSnapshot().queue).toEqual([]);
    act(() => streams.forEach((s) => s.end()));
    await flush();
    expect(streams).toHaveLength(2);
  });
});

describe("taking the prompt back", () => {
  it("stops the comparison, removes it from every panel and puts it back in the composer", async () => {
    await renderArena();
    sendFromComposer("take me back");
    await waitFor(() => expect(streams).toHaveLength(2));
    act(() => streams[0].push("half"));
    await flush();

    const [takeBack] = screen.getAllByRole("button", { name: "Take back my message" });
    fireEvent.click(takeBack);

    expect(streams.every((s) => s.signal.aborted)).toBe(true);
    await waitFor(() => expect(box().value).toBe("take me back"));
    expect(screen.queryByText("half")).toBeNull();
    expect(getArenaSnapshot().panels.every((p) => p.messages.length === 0)).toBe(true);
    expect(screen.queryByRole("button", { name: STOP })).toBeNull();
  });
});

describe("regenerating one panel's answer", () => {
  it("is offered on each panel once the comparison ended, and reruns that panel only", async () => {
    await renderArena();
    sendFromComposer("compare");
    await waitFor(() => expect(streams).toHaveLength(2));
    expect(screen.queryByRole("button", { name: "Regenerate the answer" })).toBeNull();
    act(() => {
      streams[0].push("old one");
      streams[1].push("old two");
      streams.forEach((s) => s.end());
    });
    const regenerate = await screen.findAllByRole("button", { name: "Regenerate the answer" });
    expect(regenerate).toHaveLength(2);

    fireEvent.click(regenerate[1]);

    await waitFor(() => expect(streams).toHaveLength(3));
    expect(streams[2].url).toContain("/arena/2/");
    expect(streams[2].body.question).toBe("compare");
    act(() => {
      streams[2].push("new two");
      streams[2].end();
    });
    expect(await screen.findByText("new two")).toBeTruthy();
    expect(screen.queryByText("old two")).toBeNull();
    expect(screen.getByText("old one")).toBeTruthy();
  });
});

describe("signals", () => {
  it("a comparison that ends after the page was left is unseen until the Arena is opened", async () => {
    const view = await renderArena();
    sendFromComposer("q");
    await waitFor(() => expect(streams).toHaveLength(2));
    view.unmount();
    act(() => streams.forEach((s) => s.end()));
    await waitFor(() => expect(getArenaStatus()).toBe("done-unseen"));

    await renderArena();
    expect(getArenaStatus()).toBe("idle");
  });
});
