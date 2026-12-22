// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act } from "@testing-library/react";

// "Regenerate the answer": ONE action per answer (finished, red error,
// "Answer interrupted"), on every answer since 1.5.0, and on a question that
// has no answer; never while this conversation has a turn. It replaces the
// exchange and everything after it: the old rows leave the thread at once,
// the question shows again with the new answer streaming, and a refusal puts
// the old rows back with a notice in the interface language. Regenerating an
// answer that other messages follow asks a confirmation first
// (ConversationPage.gestures.test.jsx); these tests regenerate the last one.

const { tracedFetchMock, navigateMock, locationMock, loggerMock } = vi.hoisted(() => ({
  tracedFetchMock: vi.fn(),
  navigateMock: vi.fn(),
  locationMock: { pathname: "/conversation/7", state: null },
  loggerMock: { log: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() },
}));

vi.mock("../utils/logger", async (importOriginal) => {
  const mod = await importOriginal();
  return { ...mod, createLogger: () => loggerMock };
});

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn(async () => []) },
  apiClient: { get: vi.fn(async () => []) },
  tracedFetch: tracedFetchMock,
}));

vi.mock("react-router-dom", () => ({
  useParams: () => ({ id: "7" }),
  useNavigate: () => navigateMock,
  useLocation: () => locationMock,
}));

vi.mock("../components/Sidebar", () => ({ default: () => null }));
vi.mock("../components/ChatCollapsibleSection", () => ({ default: () => null }));
vi.mock("../components/ConversationHeader", () => ({ default: () => null }));
vi.mock("../components/TypingIndicator", () => ({ default: () => null }));
vi.mock("../components/MarkdownRenderer", () => ({
  default: ({ content }) => <div data-testid="bubble">{content}</div>,
}));
vi.mock("../components/QuestionInput", () => ({
  default: ({ onSend }) => <button onClick={() => onSend("next", [], [])}>SEND</button>,
}));

import ConversationPage from "./ConversationPage.jsx";
import apiClient from "../services/api/client";
import { resetTurnStore, send as sendTurn, stop as stopTurn } from "../shared/turns/turnStore";
import { ERROR_SENTINEL } from "../utils/messageContent";
import i18n from "../i18n";

const conversationDetail = {
  id: 7,
  name: "Named chat",
  messages: [{ id: 1, sender: "user", content: "x", client_turn_id: "turn-1" }],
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

let rows;
let queryBodies;
let onQuery;
let busyOther;

const routeFetch = async (url, options = {}) => {
  const u = String(url);
  if (u.includes("/conversations/8/query")) return busyOther;
  if (u.includes("/query")) {
    queryBodies.push(JSON.parse(options.body));
    return onQuery(options);
  }
  if (u.includes("/llms/local")) return { ok: true, json: async () => [{ id: 1, name: "Model" }] };
  if (u.includes("generate_title")) return streamOf();
  if (u.endsWith("/conversations/7")) return { ok: true, json: async () => conversationDetail };
  if (u.includes("fetch_messages")) return { ok: true, json: async () => rows };
  return { ok: true, json: async () => [] };
};

const renderWith = async (initialRows) => {
  rows = initialRows;
  apiClient.get.mockImplementation(async () => rows);
  render(<ConversationPage />);
  await waitFor(() => expect(apiClient.get).toHaveBeenCalled());
  await act(async () => {});
  await screen.findByText("SEND");
};

const regenerateButtons = () => screen.queryAllByRole("button", { name: "Regenerate the answer" });
// The last answer's: regenerating it asks nothing.
const lastRegenerate = () => regenerateButtons().at(-1);
const texts = () => screen.queryAllByTestId("bubble").map((n) => n.textContent);

const OLD = [
  { id: 11, sender: "user", content: "first", client_turn_id: "turn-11" },
  { id: 12, sender: "llm", content: "first answer" },
  { id: 13, sender: "user", content: "second", client_turn_id: "turn-13" },
  { id: 14, sender: "llm", content: "second answer" },
];

beforeEach(() => {
  resetTurnStore();
  vi.clearAllMocks();
  Element.prototype.scrollTo = () => {};
  queryBodies = [];
  busyOther = null;
  onQuery = () => streamOf();
  tracedFetchMock.mockImplementation(routeFetch);
});

afterEach(async () => {
  cleanup();
  await i18n.changeLanguage("en");
});

describe("where Regenerate the answer is offered", () => {
  it("is on every answer, each in its own row", async () => {
    await renderWith(OLD);

    const buttons = regenerateButtons();
    expect(buttons).toHaveLength(2);
    expect(screen.getByText("first answer").closest(".group").contains(buttons[0])).toBe(true);
    expect(screen.getByText("second answer").closest(".group").contains(buttons[1])).toBe(true);
  });

  it.each([
    ["a red error", `${ERROR_SENTINEL} I apologize, it failed.`],
    ["an interrupted answer", "[The answer was interrupted.]"],
  ])("is on a last answer that ended as %s", async (_label, content) => {
    await renderWith([
      { id: 11, sender: "user", content: "first", client_turn_id: "turn-11" },
      { id: 12, sender: "llm", content },
    ]);

    expect(regenerateButtons()).toHaveLength(1);
  });

  it("is on a last question that has no answer, never on a question that has one", async () => {
    await renderWith([
      { id: 11, sender: "user", content: "first", client_turn_id: "turn-11" },
      { id: 12, sender: "llm", content: "first answer" },
      { id: 13, sender: "user", content: "put back after a restart", client_turn_id: "turn-13" },
    ]);

    const buttons = regenerateButtons();
    expect(buttons).toHaveLength(2);
    expect(screen.getByText("first").closest(".group").contains(buttons[0])).toBe(false);
    const lastQuestion = screen.getByText("put back after a restart");
    expect(lastQuestion.closest(".group").contains(buttons[1])).toBe(true);
  });

  it("is not offered while an answer is being written in this conversation", async () => {
    onQuery = () => openStreamOf({ t: "turn", user_message_id: 15 });
    await renderWith(OLD);
    expect(regenerateButtons()).toHaveLength(2);

    fireEvent.click(screen.getByText("SEND"));

    await waitFor(() => expect(queryBodies).toHaveLength(1));
    expect(regenerateButtons()).toHaveLength(0);
  });

  it("is not offered on an empty conversation", async () => {
    await renderWith([]);
    expect(regenerateButtons()).toHaveLength(0);
  });

  it("is reachable from the keyboard: a real button, and its row shows on focus", async () => {
    await renderWith(OLD);

    const [button] = regenerateButtons();
    expect(button.tagName).toBe("BUTTON");
    expect(button.getAttribute("tabindex")).not.toBe("-1");
    expect(button.parentElement.className).toMatch(/group-focus-within:opacity-100/);
  });
});

describe("regenerating", () => {
  it("posts the regenerate request alone, replaces the old answer at once and streams the new one", async () => {
    let finish;
    onQuery = () => {
      const queue = [
        line({ t: "turn", user_message_id: 15, client_turn_id: "x" }),
        line({ t: "answer", text: "a fresh answer" }),
      ];
      return {
        ok: true,
        body: {
          getReader: () => ({
            read: () =>
              queue.length
                ? Promise.resolve(queue.shift())
                : new Promise((resolve) => {
                    finish = () => resolve({ done: true, value: undefined });
                  }),
          }),
        },
      };
    };
    await renderWith(OLD);

    fireEvent.click(lastRegenerate());

    await waitFor(() => expect(queryBodies).toHaveLength(1));
    const body = queryBodies[0];
    expect(body.regenerate).toBe(true);
    expect(body.regenerate_user_message_id).toBe(13);
    expect(body.client_turn_id).toMatch(/^[0-9a-f-]{36}$/);
    expect(body).not.toHaveProperty("question");
    expect(body).not.toHaveProperty("images");
    expect(body).not.toHaveProperty("attachments");

    await screen.findByText("a fresh answer");
    // The replaced answer and the old question row are gone; the question
    // shows once, with the answer; earlier turns are untouched.
    expect(screen.queryByText("second answer")).toBeNull();
    expect(texts()).toEqual(["first answer", "a fresh answer"]);
    expect(screen.getAllByText("second")).toHaveLength(1);
    expect(regenerateButtons()).toHaveLength(0);

    // After the turn, the refetch brings the rewritten rows.
    rows = [
      OLD[0],
      OLD[1],
      { id: 15, sender: "user", content: "second", client_turn_id: "turn-15" },
      { id: 16, sender: "llm", content: "a fresh answer" },
    ];
    await act(async () => {
      queryBodies.length = 0;
      onQuery = () => streamOf();
    });
    await act(async () => {
      finish();
    });
    await waitFor(() => expect(regenerateButtons()).toHaveLength(2));
    expect(texts()).toEqual(["first answer", "a fresh answer"]);
    expect(screen.queryByText("second answer")).toBeNull();
  });

  it("works on a last answer that ended in a red error", async () => {
    onQuery = () => openStreamOf({ t: "answer", text: "recovered" });
    await renderWith([
      { id: 11, sender: "user", content: "first", client_turn_id: "turn-11" },
      { id: 12, sender: "llm", content: `${ERROR_SENTINEL} I apologize, it failed.` },
    ]);

    fireEvent.click(lastRegenerate());

    await screen.findByText("recovered");
    expect(queryBodies[0].regenerate_user_message_id).toBe(11);
    expect(screen.queryByText(/apologize/)).toBeNull();
  });

  it("works on an interrupted answer", async () => {
    onQuery = () => openStreamOf({ t: "answer", text: "complete this time" });
    await renderWith([
      { id: 11, sender: "user", content: "first", client_turn_id: "turn-11" },
      { id: 12, sender: "llm", content: "[The answer was interrupted.]" },
    ]);

    fireEvent.click(lastRegenerate());

    await screen.findByText("complete this time");
    expect(screen.queryByText("Answer interrupted")).toBeNull();
  });

  it("answers an unanswered last question", async () => {
    onQuery = () => openStreamOf({ t: "answer", text: "at last" });
    await renderWith([
      { id: 11, sender: "user", content: "never answered", client_turn_id: "turn-11" },
    ]);

    fireEvent.click(lastRegenerate());

    await screen.findByText("at last");
    expect(queryBodies[0].regenerate_user_message_id).toBe(11);
    expect(screen.getAllByText("never answered")).toHaveLength(1);
  });
});

describe("a regenerate in progress", () => {
  // A stream that waits for `release()`, then names the turn and stays open
  // until its request aborts.
  const gatedStream = (signal) => {
    let release;
    const gate = new Promise((resolve) => {
      release = resolve;
    });
    let sent = false;
    return {
      release,
      response: {
        ok: true,
        body: {
          getReader: () => ({
            read: async () => {
              if (!sent) {
                await gate;
                sent = true;
                return line({ t: "turn", user_message_id: 15 });
              }
              const aborted = () => Object.assign(new Error("Aborted"), { name: "AbortError" });
              if (signal.aborted) {
                throw aborted();
              }
              return new Promise((_, reject) =>
                signal.addEventListener("abort", () => reject(aborted()))
              );
            },
          }),
        },
      },
    };
  };

  it("does not offer Take back on the regenerated question; a normal send does", async () => {
    onQuery = () => openStreamOf({ t: "turn", user_message_id: 15 });
    await renderWith(OLD);

    fireEvent.click(lastRegenerate());
    await waitFor(() => expect(queryBodies).toHaveLength(1));
    await screen.findAllByText("second");
    expect(screen.queryByText("Take back my message")).toBeNull();

    cleanup();
    resetTurnStore();
    await renderWith(OLD);
    fireEvent.click(screen.getByText("SEND"));
    expect(await screen.findByText("Take back my message")).toBeTruthy();
  });

  it("is stopped like any turn: the question stays in the thread, nothing is taken back", async () => {
    let stream;
    onQuery = (options) => {
      stream = gatedStream(options.signal);
      return stream.response;
    };
    await renderWith(OLD);

    fireEvent.click(lastRegenerate());
    await waitFor(() => expect(queryBodies).toHaveLength(1));
    act(() => stopTurn("7"));
    rows = [
      OLD[0],
      OLD[1],
      { id: 15, sender: "user", content: "second", client_turn_id: "turn-15" },
      { id: 16, sender: "llm", content: "[The answer was interrupted.]" },
    ];
    await act(async () => stream.release());

    await screen.findByText("Answer interrupted");
    expect(screen.getAllByText("second")).toHaveLength(1);
    expect(screen.queryByText("second answer")).toBeNull();
    expect(screen.queryByText("Take back my message")).toBeNull();
    // The interrupted regenerate can be regenerated again.
    await waitFor(() => expect(regenerateButtons()).toHaveLength(2));
  });
});

describe("a regenerate waiting behind another conversation", () => {
  // Conversation 8 holds the engine until the test ends.
  const holdEngineElsewhere = async () => {
    busyOther = openStreamOf({ t: "turn", user_message_id: 99 });
    sendTurn("8", { question: "elsewhere" });
    await waitFor(() =>
      expect(tracedFetchMock.mock.calls.some(([u]) => /8\/query/.test(u))).toBe(true)
    );
  };
  const postedHere = () => queryBodies.length;

  it("says it is waiting on the answer, keeps it, and can be cancelled", async () => {
    await renderWith(OLD);
    await holdEngineElsewhere();

    fireEvent.click(lastRegenerate());

    expect(await screen.findByText("Waiting to regenerate…")).toBeTruthy();
    expect(screen.getByText("second answer")).toBeTruthy();
    expect(regenerateButtons()).toHaveLength(0);
    expect(postedHere()).toBe(0);

    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));

    await waitFor(() => expect(screen.queryByText("Waiting to regenerate…")).toBeNull());
    expect(screen.getByText("second answer")).toBeTruthy();
    expect(regenerateButtons()).toHaveLength(2);
    expect(postedHere()).toBe(0);
  });

  it("is cancelled by Escape in this conversation", async () => {
    await renderWith(OLD);
    await holdEngineElsewhere();
    fireEvent.click(lastRegenerate());
    await screen.findByText("Waiting to regenerate…");

    fireEvent.keyDown(window, { key: "Escape" });

    await waitFor(() => expect(screen.queryByText("Waiting to regenerate…")).toBeNull());
    expect(postedHere()).toBe(0);
  });

  it("says it in the interface language", async () => {
    await i18n.changeLanguage("fr");
    await renderWith(OLD);
    await holdEngineElsewhere();
    fireEvent.click(screen.getAllByRole("button", { name: "Relancer la réponse" }).at(-1));

    expect(await screen.findByText("En attente pour relancer la réponse…")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Annuler" })).toBeTruthy();
  });
});

describe("a send that persisted nothing", () => {
  it("offers no regenerate, on the previous exchange or anywhere, until the refetch", async () => {
    onQuery = () => ({ ok: false, status: 503, json: async () => ({}) });
    await renderWith(OLD);

    fireEvent.click(screen.getByText("SEND"));

    await screen.findByText(/I apologize/);
    expect(regenerateButtons()).toHaveLength(0);
  });
});

describe("a refused regenerate", () => {
  it.each([
    ["nothing_to_regenerate", /nothing to regenerate/i],
    ["summarized_zone", /summarized part of the conversation/],
    ["turn_in_progress", /still busy/],
    ["history_unclear", /could not be matched safely/],
  ])("%s: says why and brings the old rows back", async (reason, sentence) => {
    onQuery = () =>
      streamOf(
        { t: "error", text: `${ERROR_SENTINEL} refused`, refused: reason },
        { t: "done", user_message_id: null, assistant_message_id: null }
      );
    await renderWith(OLD);

    fireEvent.click(lastRegenerate());

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toMatch(sentence);
    await waitFor(() => expect(texts()).toEqual(["first answer", "second answer"]));
    // No red bubble, and the action is back.
    expect(screen.queryByText(/refused/)).toBeNull();
    expect(regenerateButtons()).toHaveLength(2);
    // A refusal the user's gesture met is no defect: never an ERROR record.
    expect(loggerMock.error).not.toHaveBeenCalled();
  });

  it("a 409 pre-check is the same notice", async () => {
    onQuery = () => ({
      ok: false,
      status: 409,
      json: async () => ({ error: { detail: { reason: "summarized_zone" } } }),
    });
    await renderWith(OLD);

    fireEvent.click(lastRegenerate());

    expect((await screen.findByRole("alert")).textContent).toMatch(/summarized part/);
    expect(loggerMock.error).not.toHaveBeenCalled();
    await waitFor(() => expect(texts()).toEqual(["first answer", "second answer"]));
  });

  it("a connection lost before the turn says the thread may not have changed", async () => {
    onQuery = () => ({
      ok: true,
      body: {
        getReader: () => ({
          read: async () => {
            throw new Error("socket closed");
          },
        }),
      },
    });
    await renderWith(OLD);

    fireEvent.click(lastRegenerate());

    expect((await screen.findByRole("alert")).textContent).toMatch(/may not have been regenerated/);
    await waitFor(() => expect(texts()).toEqual(["first answer", "second answer"]));
  });

  it("says it in the interface language", async () => {
    await i18n.changeLanguage("fr");
    onQuery = () =>
      streamOf(
        { t: "error", text: `${ERROR_SENTINEL} refused`, refused: "summarized_zone" },
        { t: "done", user_message_id: null, assistant_message_id: null }
      );
    await renderWith(OLD);

    fireEvent.click(screen.getAllByRole("button", { name: "Relancer la réponse" }).at(-1));

    expect((await screen.findByRole("alert")).textContent).toMatch(
      /Ce message fait partie de la partie résumée/
    );
  });
});

describe("the interface strings", () => {
  const REASONS = [
    "nothing_to_regenerate",
    "summarized_zone",
    "turn_in_progress",
    "history_unclear",
    "failed",
    "unsure",
    "waiting",
    "cancel",
  ];

  it.each([
    ["en", "Regenerate the answer"],
    ["fr", "Relancer la réponse"],
    ["es", "Regenerar la respuesta"],
    ["zh", "重新生成回答"],
  ])("has the label and one notice per reason in %s", async (lng, label) => {
    await i18n.changeLanguage(lng);
    expect(i18n.t("chat:message.regenerate")).toBe(label);
    for (const reason of REASONS) {
      const text = i18n.t(`chat:regenerate.${reason}`);
      expect(text).not.toBe(`regenerate.${reason}`);
      expect(text.length).toBeGreaterThan(1);
    }
  });
});
