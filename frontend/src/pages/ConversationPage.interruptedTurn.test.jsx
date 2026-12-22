// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act } from "@testing-library/react";

// A turn stopped before the model wrote a word (1.4.0): the backend stores the
// line its thread closure writes, "[The answer was interrupted.]". The thread
// shows "Answer interrupted" in the interface language, small and muted, in
// place of the answer bubble -- never the raw line, never the red error
// bubble, never a record for the bug counter. The stream's `turn` event (the
// question is persisted) is not the model speaking: it changes nothing on the
// page.

const { tracedFetchMock, navigateMock, locationMock, loggerMock } = vi.hoisted(() => ({
  tracedFetchMock: vi.fn(),
  navigateMock: vi.fn(),
  locationMock: { pathname: "/conversation/7", state: null },
  loggerMock: { log: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() },
}));

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn(async () => []) },
  apiClient: { get: vi.fn(async () => []) },
  tracedFetch: tracedFetchMock,
}));

vi.mock("../utils/logger", async (importOriginal) => {
  const mod = await importOriginal();
  return { ...mod, createLogger: () => loggerMock };
});

vi.mock("react-router-dom", () => ({
  useParams: () => ({ id: "7" }),
  useNavigate: () => navigateMock,
  useLocation: () => locationMock,
}));

vi.mock("../components/Sidebar", () => ({ default: () => null }));
vi.mock("../components/ChatCollapsibleSection", () => ({ default: () => null }));
vi.mock("../components/ConversationHeader", () => ({ default: () => null }));
vi.mock("../components/TypingIndicator", () => ({
  default: () => <span data-testid="typing" />,
}));
vi.mock("../components/TraceStrip", () => ({
  default: ({ events }) => <div data-testid="trace">{events.length}</div>,
}));
vi.mock("../components/MarkdownRenderer", () => ({
  default: ({ content }) => <div data-testid="answer">{content}</div>,
}));
vi.mock("../components/QuestionInput", () => ({
  default: ({ onSend }) => <button onClick={() => onSend("hi", [], [])}>SEND</button>,
}));

import ConversationPage from "./ConversationPage.jsx";
import apiClient from "../services/api/client";
import { resetTurnStore } from "../shared/turns/turnStore";
import i18n from "../i18n";

const MARKER = "[The answer was interrupted.]";
const NOTICE_EN = "*This model doesn't support images — your image was ignored.*";

const conversationDetail = {
  id: 7,
  // Still at the default name, with no rows: the first-reply hint shows.
  name: "New Conversation",
  messages: [],
  llm_id: 1,
  temperature: 0.7,
  top_p: 0.9,
  max_tokens: 512,
  custom_prompt: "",
};

const encoder = new TextEncoder();
const line = (e) => ({ done: false, value: encoder.encode(`${JSON.stringify(e)}\n`) });

const streamOf = (...events) => {
  const queue = events.map(line);
  queue.push({ done: true, value: undefined });
  return { ok: true, body: { getReader: () => ({ read: async () => queue.shift() }) } };
};

// A stream that delivers `events`, then stays open (the model is loading).
const openStreamOf = (...events) => {
  const queue = events.map(line);
  return {
    ok: true,
    body: {
      getReader: () => ({
        read: () => (queue.length ? Promise.resolve(queue.shift()) : new Promise(() => {})),
      }),
    },
  };
};

const routeFetch =
  ({ query = () => streamOf(), messages = [] } = {}) =>
  async (url) => {
    const u = String(url);
    if (u.includes("/query")) return query();
    if (u.includes("generate_title")) return streamOf();
    if (u.endsWith("/conversations/7")) return { ok: true, json: async () => conversationDetail };
    if (u.includes("fetch_messages")) return { ok: true, json: async () => messages };
    return { ok: true, json: async () => [] };
  };

const renderAndSettle = async () => {
  render(<ConversationPage />);
  await waitFor(() => expect(apiClient.get).toHaveBeenCalled());
  await act(async () => {});
  await screen.findByText("SEND");
};

const reloadWith = async (rows) => {
  tracedFetchMock.mockImplementation(routeFetch({ messages: rows }));
  apiClient.get.mockImplementation(async () => rows);
  await renderAndSettle();
};

const turn = (content, trace = null) => [
  { id: 11, sender: "user", content: "hi", starred: false },
  { id: 12, sender: "llm", content, starred: false, trace },
];

beforeEach(() => {
  resetTurnStore();
  vi.clearAllMocks();
  Element.prototype.scrollTo = () => {};
  apiClient.get.mockImplementation(async () => []);
});

afterEach(async () => {
  cleanup();
  await i18n.changeLanguage("en");
});

describe("an interrupted answer, after a reload", () => {
  it("shows the muted label in place of the answer bubble, never the raw line", async () => {
    await reloadWith(turn(MARKER));

    const label = await screen.findByText("Answer interrupted");
    expect(label.className).toMatch(/text-xs/);
    expect(label.className).toMatch(/italic/);
    expect(label.className).not.toMatch(/red/);
    expect(screen.queryByText(MARKER, { exact: false })).toBeNull();
    expect(screen.queryByTestId("answer")).toBeNull();
    expect(screen.queryByText(/❌/)).toBeNull();
    expect(loggerMock.error).not.toHaveBeenCalled();
    expect(loggerMock.warn).not.toHaveBeenCalled();
  });

  it("is marked interrupted for the end-to-end suite", async () => {
    await reloadWith(turn(MARKER));

    await screen.findByText("Answer interrupted");
    const answer = screen.getAllByTestId("message")[1];
    expect(answer.dataset).toMatchObject({
      sender: "assistant",
      interrupted: "true",
      error: "false",
    });
    expect(answer.querySelector('[data-testid="message-interrupted"]')).toBeTruthy();
  });

  it("is in the interface language", async () => {
    await i18n.changeLanguage("fr");
    await reloadWith(turn(MARKER));

    expect(await screen.findByText("Réponse interrompue")).toBeTruthy();
  });

  it.each([
    ["es", "Respuesta interrumpida"],
    ["zh", "回答已中断"],
  ])("has its %s sentence", async (lng, sentence) => {
    await i18n.changeLanguage(lng);
    await reloadWith(turn(MARKER));

    expect(await screen.findByText(sentence)).toBeTruthy();
  });

  it("keeps the notes that opened the answer, then the label", async () => {
    const trace = [{ t: "notice", kind: "images_ignored", params: {} }];
    await reloadWith(turn(`${NOTICE_EN}\n\n${MARKER}`, trace));

    expect(await screen.findByText("Answer interrupted")).toBeTruthy();
    const answer = screen.getByTestId("answer");
    expect(answer.textContent).toBe(NOTICE_EN);
  });

  it("keeps the reasoning strip of an answer stopped while it reasoned", async () => {
    await reloadWith(turn(MARKER, [{ t: "thinking", text: "Weighing it" }]));

    expect(await screen.findByText("Answer interrupted")).toBeTruthy();
    expect(screen.getByTestId("trace").textContent).toBe("1");
  });

  it("leaves a partial answer stopped mid-way as it was written", async () => {
    await reloadWith(turn("The partial answer"));

    expect((await screen.findByTestId("answer")).textContent).toBe("The partial answer");
    expect(screen.queryByText("Answer interrupted")).toBeNull();
  });
});

describe("the turn event", () => {
  it("is not the model speaking: the first-reply wait stays up", async () => {
    tracedFetchMock.mockImplementation(
      routeFetch({
        query: () => openStreamOf({ t: "turn", user_message_id: 11, client_turn_id: null }),
      })
    );
    await renderAndSettle();

    fireEvent.click(screen.getByText("SEND"));

    expect(
      await screen.findByText(/First response may take a bit longer/, {}, { timeout: 2000 })
    ).toBeTruthy();
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 100));
    });
    expect(screen.getByText(/First response may take a bit longer/)).toBeTruthy();
    expect(screen.getByTestId("typing")).toBeTruthy();
  });

  it("changes nothing in a turn that streams normally", async () => {
    tracedFetchMock.mockImplementation(
      routeFetch({
        query: () =>
          streamOf(
            { t: "turn", user_message_id: 11, client_turn_id: "abc-1" },
            { t: "answer", text: "Hello." },
            { t: "done", user_message_id: 11, assistant_message_id: 12 }
          ),
      })
    );
    await renderAndSettle();

    fireEvent.click(screen.getByText("SEND"));

    expect((await screen.findByTestId("answer")).textContent).toBe("Hello.");
    expect(loggerMock.warn).not.toHaveBeenCalled();
  });
});

describe("copying an interrupted answer", () => {
  it("copies the notes that opened it, never the label", async () => {
    const writeText = vi.fn(async () => {});
    Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
    const trace = [{ t: "notice", kind: "images_ignored", params: {} }];
    await reloadWith(turn(`${NOTICE_EN}\n\n${MARKER}`, trace));
    await screen.findByText("Answer interrupted");

    const copies = screen.getAllByTitle("Copy message");
    fireEvent.click(copies[copies.length - 1]);

    await waitFor(() => expect(writeText).toHaveBeenCalled());
    expect(writeText).toHaveBeenCalledWith(NOTICE_EN);
  });
});

describe("a turn refused because its id was already used", () => {
  const REFUSED_FR =
    "❌ Ce message a déjà été envoyé dans cette conversation ; il n'a pas été renvoyé.";

  it("says so in the interface language when the stream refuses it, not as a bug", async () => {
    await i18n.changeLanguage("fr");
    tracedFetchMock.mockImplementation(
      routeFetch({
        query: () =>
          streamOf(
            {
              t: "error",
              text: "[ERROR_MESSAGE_SYSTEM] This message was already sent in this conversation; it was not sent again.",
              refused: "turn_id_reused",
            },
            { t: "done", user_message_id: null, assistant_message_id: null }
          ),
      })
    );
    await renderAndSettle();

    fireEvent.click(screen.getByText("SEND"));

    expect(await screen.findByText(REFUSED_FR.replace(/\s+/g, " "))).toBeTruthy();
    expect(loggerMock.error).not.toHaveBeenCalled();
  });

  it("says so when the request is a 409, writes no error row and logs no bug", async () => {
    await i18n.changeLanguage("fr");
    const calls = [];
    const route = routeFetch();
    tracedFetchMock.mockImplementation(async (url, init) => {
      calls.push(String(url));
      if (String(url).includes("/query")) {
        return {
          ok: false,
          status: 409,
          json: async () => ({
            success: false,
            error: {
              type: "STATE_CONFLICT",
              message: "This message was already sent in this conversation.",
              detail: { reason: "turn_id_reused" },
            },
          }),
        };
      }
      return route(url, init);
    });
    await renderAndSettle();

    fireEvent.click(screen.getByText("SEND"));

    expect(await screen.findByText(REFUSED_FR.replace(/\s+/g, " "))).toBeTruthy();
    expect(calls.some((u) => u.includes("store_error_message"))).toBe(false);
    expect(loggerMock.error).not.toHaveBeenCalled();
  });
});
