// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act } from "@testing-library/react";

// A conversation open while its model is updated (#560): each step of the
// update bumps the download context's completionCount, and the page takes the
// new model and its settings, without a moment where its model is missing.

const { ctx, tracedFetchMock } = vi.hoisted(() => ({
  ctx: { completionCount: 0 },
  tracedFetchMock: vi.fn(),
}));

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn(), patch: vi.fn(async () => ({})) },
  tracedFetch: tracedFetchMock,
}));
vi.mock("../contexts/DownloadModalContext", () => ({
  useDownloadModal: () => ({ completionCount: ctx.completionCount }),
}));
vi.mock("react-router-dom", () => ({
  useParams: () => ({ id: "7" }),
  useNavigate: () => vi.fn(),
  useLocation: () => ({ pathname: "/conversation/7", state: null }),
}));
const headers = vi.hoisted(() => []);
vi.mock("../components/ConversationHeader", () => ({
  default: ({ modelName, attention }) => {
    headers.push({ modelName, attention });
    return <h1 data-testid="header">{modelName}</h1>;
  },
}));
vi.mock("../components/CommandPopups", () => ({
  default: ({ settings }) => (
    <>
      <output data-testid="settings">{settings.values.temperature}</output>
      <button onClick={() => settings.setField("web_search_enabled", true)}>WEB ON</button>
    </>
  ),
}));
vi.mock("../components/QuestionInput", () => ({
  default: ({ disabled }) => <button disabled={disabled}>SEND</button>,
}));
vi.mock("../components/TypingIndicator", () => ({ default: () => null }));
vi.mock("../components/MarkdownRenderer", () => ({ default: ({ content }) => <p>{content}</p> }));

import ConversationPage from "./ConversationPage.jsx";
import {
  approvalReadMark,
  getSnapshot,
  resetTurnStore,
  setPendingApproval,
} from "../shared/turns/turnStore";
import apiClient from "../services/api/client";
import { rememberSuccessor } from "../shared/modelSuccessors";

const OLD = { id: 1, name: "Qwen3 4B", weights_available: true };
const NEW = { id: 71, name: "Qwen3.5 4B", weights_available: true };
let models;
let conversation;

const answer = (url) => {
  const path = String(url);
  if (path.includes("fetch_messages")) return [];
  if (path.endsWith("/conversations/7")) return conversation;
  if (path.endsWith("/llms/local")) return models;
  return [];
};
const conversationReads = () =>
  [...apiClient.get.mock.calls, ...tracedFetchMock.mock.calls].filter(([url]) =>
    String(url).endsWith("/conversations/7")
  ).length;

let view;
const step = async (change) => {
  change();
  ctx.completionCount += 1;
  view.rerender(<ConversationPage />);
  await act(async () => {});
};

beforeEach(async () => {
  resetTurnStore();
  Element.prototype.scrollTo = () => {};
  ctx.completionCount = 3;
  headers.length = 0;
  models = [OLD];
  conversation = { id: 7, llm_id: 1, temperature: 0.7, top_p: 0.9, custom_prompt: "" };
  apiClient.get.mockReset().mockImplementation(async (url) => answer(url));
  tracedFetchMock
    .mockReset()
    .mockImplementation(async (url) => ({ ok: true, json: async () => answer(url) }));
  view = render(<ConversationPage />);
  await waitFor(() => expect(screen.getByTestId("header").textContent).toBe("Qwen3 4B"));
});
afterEach(cleanup);

describe("a conversation open while its model is updated", () => {
  it("takes the new model and its settings, never without a model on the way", async () => {
    await step(() => {
      models = [OLD, NEW];
    });
    expect(screen.getByTestId("header").textContent).toBe("Qwen3 4B");
    headers.length = 0;

    // The move, then the deletion, seen in one read by a slow window. The list
    // may land before the conversation: the model that replaced it is known.
    rememberSuccessor(OLD, NEW.id);
    await step(() => {
      models = [NEW];
      conversation = { ...conversation, llm_id: 71, temperature: 0.6 };
    });
    await waitFor(() => expect(screen.getByTestId("header").textContent).toBe("Qwen3.5 4B"));
    expect(screen.getByTestId("settings").textContent).toBe("0.6");
    expect(screen.getByText("SEND").disabled).toBe(false);
    expect(headers.map(({ modelName }) => modelName)).not.toContain("");
  });

  it("reads the conversation again when a setting was saved while it was read", async () => {
    // The first read answers with the row from before the save, once the save is made.
    let release;
    const held = new Promise((resolve) => {
      release = resolve;
    });
    let reads = 0;
    apiClient.get.mockImplementation(async (url) => {
      if (!String(url).endsWith("/conversations/7")) return answer(url);
      reads += 1;
      const seen = { ...conversation };
      if (reads === 1) await held;
      return seen;
    });
    await step(() => {
      models = [OLD, NEW];
      conversation = { ...conversation, llm_id: 71 };
    });
    await act(async () => {
      fireEvent.click(screen.getByText("WEB ON"));
      conversation = { ...conversation, web_search_enabled: true };
      release();
    });
    await waitFor(() => expect(screen.getByTestId("header").textContent).toBe("Qwen3.5 4B"));
    expect(reads).toBe(2);
  });

  it("reads the thread again when a card waited: the move refused it", async () => {
    const waiting = { approval_id: "ap-1", assistant_message_id: 2, mode: "ask", calls: [] };
    const threadReads = () =>
      tracedFetchMock.mock.calls.filter(([url]) => String(url).includes("fetch_messages")).length;
    act(() => setPendingApproval("7", waiting, { since: approvalReadMark() }));
    const reads = threadReads();
    await step(() => {
      models = [OLD, NEW];
      conversation = { ...conversation, llm_id: 71 };
    });
    await waitFor(() => expect(threadReads()).toBe(reads + 1));
    await waitFor(() => expect(getSnapshot("7").pendingApproval).toBeNull());
  });

  it("reads nothing more for a completion that came before it was opened", async () => {
    const reads = conversationReads();
    view.rerender(<ConversationPage />);
    await act(async () => {});
    expect(conversationReads()).toBe(reads);
  });
});
