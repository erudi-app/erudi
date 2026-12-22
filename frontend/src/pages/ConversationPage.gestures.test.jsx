// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act, within } from "@testing-library/react";

// Edit, regenerate and take back anywhere (1.5.0). Every message of the user
// offers "Edit this message" (an inline composer prefilled from its record),
// every answer "Regenerate the answer", the last exchange "Delete" (the take-
// back, also after the turn: the last answer goes, its message comes back in
// the composer). None of them while an answer is written, while messages
// wait, or in the summarized part. Editing or regenerating above another
// message of the user asks ONE generic confirmation, the same for both; the
// last message or answer asks nothing. The "Summary" separator of the last
// automatic compaction sits above the first message it kept.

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
vi.mock("../components/TypingIndicator", () => ({ default: () => null }));
vi.mock("../components/TraceStrip", () => ({ default: () => null }));
vi.mock("../components/MarkdownRenderer", () => ({
  default: ({ content }) => <div data-testid="answer">{content}</div>,
}));

import ConversationPage from "./ConversationPage.jsx";
import apiClient from "../services/api/client";
import { getSnapshot, resetTurnStore, send as sendTurn } from "../shared/turns/turnStore";
import { resetComposerDrafts } from "../shared/composerDrafts";
import { ERROR_SENTINEL } from "../utils/messageContent";

const EDIT = "Edit this message";
const REGENERATE = "Regenerate the answer";
// The Delete button's accessible name says what it does: the last answer
// goes and its message comes back (or, with no answer, the message itself).
const DELETE = "Delete this answer and put my message back in the composer";
const DELETE_MESSAGE = "Delete this message and put it back in the composer";
const IMG = "data:image/png;base64,AAAA";
const PASTED_PATH = "/data/erudi/pasted-images/paste-1-abc.png";

const encoder = new TextEncoder();
const streamOf = (...events) => {
  const queue = events.map((e) => ({
    done: false,
    value: encoder.encode(`${JSON.stringify(e)}\n`),
  }));
  queue.push({ done: true, value: undefined });
  return { ok: true, body: { getReader: () => ({ read: async () => queue.shift() }) } };
};
const openStreamOf = (...events) => {
  const queue = events.map((e) => ({
    done: false,
    value: encoder.encode(`${JSON.stringify(e)}\n`),
  }));
  return {
    ok: true,
    body: {
      getReader: () => ({
        read: () => (queue.length ? Promise.resolve(queue.shift()) : new Promise(() => {})),
      }),
    },
  };
};

const user = (id, content, extra = {}) => ({
  id,
  sender: "user",
  content,
  client_turn_id: `turn-${id}`,
  attachments: { question: content, image_paths: null, attachments: null },
  summarized: false,
  ...extra,
});
const answer = (id, content, extra = {}) => ({
  id,
  sender: "llm",
  content,
  summarized: false,
  ...extra,
});

const THREAD = [
  user(11, "first"),
  answer(12, "first answer"),
  user(13, "second"),
  answer(14, "second answer"),
  user(15, "third"),
  answer(16, "third answer"),
];

let rows;
let queryBodies;
let onQuery;
let retracts;
let retractAnswer;

const routeFetch = async (url, options = {}) => {
  const u = String(url);
  if (u.includes("/conversations/8/query")) return openStreamOf({ t: "answer", text: "other" });
  if (u.includes("/query")) {
    queryBodies.push(JSON.parse(options.body));
    return onQuery(options);
  }
  const retract = u.match(/conversations\/7\/turns\/([^/]+)\/retract$/);
  if (retract) {
    retracts.push(retract[1]);
    return retractAnswer();
  }
  if (u.includes("/llms/local")) return { ok: true, json: async () => [{ id: 1, name: "Model" }] };
  if (u.includes("generate_title")) return streamOf();
  if (u.endsWith("/conversations/7")) {
    return {
      ok: true,
      json: async () => ({ id: 7, name: "Named chat", messages: rows, llm_id: 1 }),
    };
  }
  if (u.includes("fetch_messages")) return { ok: true, json: async () => rows };
  return { ok: true, json: async () => [] };
};

const readImage = vi.fn();
const savePasted = vi.fn();

const renderWith = async (initialRows) => {
  rows = initialRows;
  render(<ConversationPage />);
  await waitFor(() => expect(apiClient.get).toHaveBeenCalled());
  await act(async () => {});
  await screen.findByRole("combobox");
};

const rowOf = (text) => screen.getByText(text).closest('[data-testid="message"]');
const actionIn = (text, name) => within(rowOf(text)).queryByRole("button", { name });
const box = () => screen.getByRole("combobox");

beforeEach(() => {
  resetTurnStore();
  resetComposerDrafts();
  vi.clearAllMocks();
  Element.prototype.scrollTo = () => {};
  queryBodies = [];
  retracts = [];
  onQuery = () => openStreamOf({ t: "turn", user_message_id: 99 }, { t: "answer", text: "new" });
  retractAnswer = async () => ({
    ok: true,
    json: async () => ({ removed: true, title_reset: false }),
  });
  readImage.mockResolvedValue({ ok: true, dataUrl: IMG });
  savePasted.mockResolvedValue("/data/erudi/pasted-images/paste-resaved.png");
  window.fsAPI = { readImageAsDataURL: readImage };
  window.imageAPI = { savePasted };
  apiClient.get.mockImplementation(async () => rows);
  tracedFetchMock.mockImplementation(routeFetch);
});

afterEach(cleanup);

describe("the hover actions", () => {
  it("offer Edit on every message, Regenerate on every answer, Delete on the last answer", async () => {
    await renderWith(THREAD);

    for (const text of ["first", "second", "third"]) {
      expect(actionIn(text, EDIT)).toBeTruthy();
      expect(actionIn(text, REGENERATE)).toBeNull();
    }
    for (const text of ["first answer", "second answer", "third answer"]) {
      expect(actionIn(text, REGENERATE)).toBeTruthy();
      expect(actionIn(text, EDIT)).toBeNull();
    }
    expect(screen.getAllByRole("button", { name: DELETE })).toHaveLength(1);
    expect(actionIn("third answer", DELETE)).toBeTruthy();
    // Every action shows the app's focus ring from the keyboard.
    for (const button of [
      actionIn("second", EDIT),
      actionIn("second answer", REGENERATE),
      actionIn("third answer", DELETE),
    ]) {
      expect(button.className).toContain("focus-visible:ring-2");
      expect(button.className).toContain("focus-visible:ring-emerald-400/60");
    }
    // In the row revealed by hover and by keyboard focus.
    const row = actionIn("second", EDIT).parentElement;
    expect(row.className).toContain("group-hover:opacity-100");
    expect(row.className).toContain("group-focus-within:opacity-100");
  });

  it("are hidden on the rows of the summarized part, the take-back with the last message", async () => {
    await renderWith([
      user(11, "first", { summarized: true }),
      answer(12, "first answer", { summarized: true }),
      user(13, "second"),
      answer(14, "second answer"),
    ]);
    expect(actionIn("first", EDIT)).toBeNull();
    expect(actionIn("first answer", REGENERATE)).toBeNull();
    expect(actionIn("second", EDIT)).toBeTruthy();
    expect(actionIn("second answer", REGENERATE)).toBeTruthy();
    expect(actionIn("second answer", DELETE)).toBeTruthy();
    cleanup();

    // A /compact froze everything: nothing is offered at all.
    await renderWith([
      user(11, "first", { summarized: true }),
      answer(12, "first answer", { summarized: true }),
    ]);
    expect(screen.queryByRole("button", { name: EDIT })).toBeNull();
    expect(screen.queryByRole("button", { name: REGENERATE })).toBeNull();
    expect(screen.queryByRole("button", { name: DELETE })).toBeNull();
  });

  it("are hidden while an answer is being written in this conversation", async () => {
    await renderWith(THREAD);
    act(() => sendTurn("7", { question: "fourth" }));
    await screen.findByText("new");
    expect(screen.queryByRole("button", { name: EDIT })).toBeNull();
    expect(screen.queryByRole("button", { name: REGENERATE })).toBeNull();
    expect(screen.queryByRole("button", { name: DELETE })).toBeNull();
  });

  it("are hidden while messages wait in the queue", async () => {
    await renderWith(THREAD);
    // Another conversation holds the engine: this one's message waits.
    act(() => sendTurn("8", { question: "elsewhere" }));
    act(() => sendTurn("7", { question: "waiting" }));
    await waitFor(() => expect(getSnapshot("7").queue).toHaveLength(1));
    expect(screen.queryByRole("button", { name: EDIT })).toBeNull();
    expect(screen.queryByRole("button", { name: REGENERATE })).toBeNull();
    expect(screen.queryByRole("button", { name: DELETE })).toBeNull();
  });
});

describe("editing a message", () => {
  const RECORDED = [
    user(11, "first"),
    answer(12, "first answer"),
    user(13, "second [image_path:/data/erudi/pasted-images/paste-1-abc.png]", {
      attachments: {
        question: "second",
        image_paths: [PASTED_PATH],
        attachments: ["/docs/report.pdf"],
      },
    }),
    answer(14, "second answer"),
  ];

  it("opens an inline composer prefilled from the message's record", async () => {
    await renderWith(RECORDED);
    fireEvent.click(actionIn("first", EDIT));
    const editor = await screen.findByTestId("message-editor");
    expect(within(editor).getByTestId("message-editor-input").value).toBe("first");
    cleanup();

    await renderWith(RECORDED);
    const second = screen.getAllByTestId("message")[2];
    fireEvent.click(within(second).getByRole("button", { name: EDIT }));
    const prefilled = await screen.findByTestId("message-editor");
    expect(within(prefilled).getByTestId("message-editor-input").value).toBe("second");
    expect(within(prefilled).getByText("report.pdf")).toBeTruthy();
    await waitFor(() => expect(within(prefilled).getAllByRole("img")).toHaveLength(1));
    expect(readImage).toHaveBeenCalledWith(PASTED_PATH);
  });

  it("in the middle asks the generic confirmation, then sends the edit and drops what follows", async () => {
    await renderWith(THREAD);
    fireEvent.click(actionIn("second", EDIT));
    const input = await screen.findByTestId("message-editor-input");
    fireEvent.change(input, { target: { value: "second, corrected" } });
    fireEvent.click(screen.getByTestId("message-editor-send"));

    const dialog = await screen.findByRole("dialog", { name: "Delete what follows?" });
    expect(dialog.textContent).toBe(
      "Delete what follows?The messages that follow will be deleted.CancelConfirm"
    );
    expect(queryBodies).toHaveLength(0);
    fireEvent.click(screen.getByTestId("drop-following-confirm"));

    await waitFor(() => expect(queryBodies).toHaveLength(1));
    expect(queryBodies[0]).toMatchObject({
      edit_of_message_id: 13,
      question: "second, corrected",
    });
    await screen.findByText("new");
    // The edited message and everything after it left the thread.
    expect(screen.queryByText("second")).toBeNull();
    expect(screen.queryByText("third")).toBeNull();
    expect(screen.queryByText("third answer")).toBeNull();
    expect(screen.getByText("first answer")).toBeTruthy();
    expect(screen.getByText("second, corrected")).toBeTruthy();
    expect(screen.queryByTestId("message-editor")).toBeNull();
  });

  it("of the last message asks nothing", async () => {
    await renderWith(THREAD);
    fireEvent.click(actionIn("third", EDIT));
    fireEvent.change(await screen.findByTestId("message-editor-input"), {
      target: { value: "third, again" },
    });
    fireEvent.click(screen.getByTestId("message-editor-send"));
    await waitFor(() => expect(queryBodies).toHaveLength(1));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(queryBodies[0]).toMatchObject({ edit_of_message_id: 15, question: "third, again" });
  });

  it("backs out of the confirmation with the editor still open and nothing sent", async () => {
    await renderWith(THREAD);
    fireEvent.click(actionIn("first", EDIT));
    fireEvent.change(await screen.findByTestId("message-editor-input"), {
      target: { value: "kept typing" },
    });
    fireEvent.click(screen.getByTestId("message-editor-send"));
    fireEvent.click(await screen.findByTestId("drop-following-cancel"));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(screen.getByTestId("message-editor-input").value).toBe("kept typing");
    expect(queryBodies).toHaveLength(0);
  });

  it("is cancelled without a trace, the focus back on its Edit button", async () => {
    await renderWith(THREAD);
    fireEvent.click(actionIn("first", EDIT));
    fireEvent.click(await screen.findByTestId("message-editor-cancel"));
    expect(screen.queryByTestId("message-editor")).toBeNull();
    expect(screen.getByText("first")).toBeTruthy();
    expect(queryBodies).toHaveLength(0);
    await waitFor(() => expect(document.activeElement).toBe(actionIn("first", EDIT)));
  });

  it("closed by Escape gives the focus back to its Edit button", async () => {
    await renderWith(THREAD);
    fireEvent.click(actionIn("second", EDIT));
    const input = await screen.findByTestId("message-editor-input");
    fireEvent.keyDown(input, { key: "Escape" });
    expect(screen.queryByTestId("message-editor")).toBeNull();
    await waitFor(() => expect(document.activeElement).toBe(actionIn("second", EDIT)));
  });

  it("cannot be sent once its message is no longer editable (now in the summarized part)", async () => {
    onQuery = () =>
      streamOf(
        { t: "turn", user_message_id: 17 },
        { t: "answer", text: "fourth answer" },
        { t: "done", user_message_id: 17, assistant_message_id: 18 }
      );
    await renderWith(THREAD);
    fireEvent.click(actionIn("first", EDIT));
    await screen.findByTestId("message-editor");
    // A message sent from the composer compacts the conversation: the first
    // exchange is now in the summarized part.
    rows = [
      user(11, "first", { summarized: true }),
      answer(12, "first answer", { summarized: true }),
      ...THREAD.slice(2),
      user(17, "fourth"),
      answer(18, "fourth answer"),
    ];
    act(() => sendTurn("7", { question: "fourth" }));
    await waitFor(() => expect(getSnapshot("7").live).toBeNull());
    await waitFor(() => expect(getSnapshot("7").settled).toBeNull());
    await screen.findByText("fourth answer");
    expect(screen.getByTestId("message-editor-send").disabled).toBe(true);
    fireEvent.keyDown(screen.getByTestId("message-editor-input"), { key: "Enter" });
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(queryBodies.filter((b) => b.edit_of_message_id !== undefined)).toHaveLength(0);
  });

  it("styles its focus the app's way: no form ring on the field, a green cue on the box", async () => {
    await renderWith(THREAD);
    fireEvent.click(actionIn("first", EDIT));
    const input = await screen.findByTestId("message-editor-input");
    for (const cls of ["border-0", "focus:outline-none", "focus:ring-0", "focus:shadow-none"]) {
      expect(input.className).toContain(cls);
    }
    expect(screen.getByTestId("message-editor").className).toContain(
      "focus-within:border-emerald-400/60"
    );
  });

  it("refused (summarized_zone) puts the rows back, says why and hands the text to the composer", async () => {
    onQuery = () =>
      streamOf(
        { t: "error", text: `${ERROR_SENTINEL} refused`, refused: "summarized_zone" },
        { t: "done", user_message_id: null, assistant_message_id: null }
      );
    await renderWith(THREAD);
    fireEvent.click(actionIn("third", EDIT));
    fireEvent.change(await screen.findByTestId("message-editor-input"), {
      target: { value: "too late" },
    });
    fireEvent.click(screen.getByTestId("message-editor-send"));

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toMatch(/summarized part of the conversation/);
    await waitFor(() => expect(box().value).toBe("too late"));
    expect(screen.getByText("third")).toBeTruthy();
    expect(screen.getByText("third answer")).toBeTruthy();
    expect(loggerMock.error).not.toHaveBeenCalled();
  });
});

describe("regenerating any answer", () => {
  it("in the middle asks the same confirmation, then regenerates from that answer's message", async () => {
    await renderWith(THREAD);
    fireEvent.click(actionIn("first answer", REGENERATE));
    await screen.findByRole("dialog", { name: "Delete what follows?" });
    expect(screen.getByTestId("drop-following-confirm")).toBeTruthy();
    expect(queryBodies).toHaveLength(0);
    fireEvent.click(screen.getByTestId("drop-following-confirm"));

    await waitFor(() => expect(queryBodies).toHaveLength(1));
    expect(queryBodies[0]).toMatchObject({ regenerate: true, regenerate_user_message_id: 11 });
    await screen.findByText("new");
    expect(screen.queryByText("second")).toBeNull();
    expect(screen.queryByText("third answer")).toBeNull();
  });

  it("of the last answer asks nothing", async () => {
    await renderWith(THREAD);
    fireEvent.click(actionIn("third answer", REGENERATE));
    await waitFor(() => expect(queryBodies).toHaveLength(1));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(queryBodies[0]).toMatchObject({ regenerate_user_message_id: 15 });
  });

  it("refused summarized_zone says so in the interface language, never an ERROR", async () => {
    onQuery = () => ({
      ok: false,
      status: 409,
      json: async () => ({ error: { detail: { reason: "summarized_zone" } } }),
    });
    await renderWith(THREAD);
    fireEvent.click(actionIn("third answer", REGENERATE));
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toMatch(/summarized part of the conversation/);
    expect(loggerMock.error).not.toHaveBeenCalled();
  });
});

describe("taking back the last exchange after its turn", () => {
  const WITH_RECORD = [
    user(11, "first"),
    answer(12, "first answer"),
    user(13, "last one [image_path:/data/erudi/pasted-images/paste-1-abc.png]", {
      attachments: {
        question: "last one",
        image_paths: [PASTED_PATH],
        attachments: ["/docs/report.pdf"],
      },
    }),
    answer(14, "last answer"),
  ];

  it("removes the last exchange by its turn name and puts the message back with its record", async () => {
    await renderWith(WITH_RECORD);
    fireEvent.change(box(), { target: { value: "typed meanwhile" } });
    fireEvent.click(actionIn("last answer", DELETE));

    await waitFor(() => expect(box().value).toBe("last one\n\ntyped meanwhile"));
    expect(retracts).toEqual(["turn-13"]);
    expect(readImage).toHaveBeenCalledWith(PASTED_PATH);
    // The record is read BEFORE the retract, which deletes a pasted image's file.
    const retractCall = tracedFetchMock.mock.calls.findIndex(([url]) =>
      String(url).endsWith("/retract")
    );
    expect(readImage.mock.invocationCallOrder[0]).toBeLessThan(
      tracedFetchMock.mock.invocationCallOrder[retractCall]
    );
    // The pasted image's file went with the exchange: saved again from its bytes.
    await waitFor(() => expect(savePasted).toHaveBeenCalledWith(IMG));
    expect(screen.getByText("report.pdf")).toBeTruthy();
    expect(queryBodies).toHaveLength(0);
  });

  it("a refusal says why, and puts nothing in the composer", async () => {
    retractAnswer = async () => ({
      ok: false,
      status: 409,
      json: async () => ({ error: { detail: { reason: "summarized_zone" } } }),
    });
    await renderWith(WITH_RECORD);
    fireEvent.click(actionIn("last answer", DELETE));
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toMatch(/summarized part of the conversation/);
    expect(box().value).toBe("");
    expect(loggerMock.error).not.toHaveBeenCalled();
  });

  it("puts nothing back when the backend removed nothing", async () => {
    retractAnswer = async () => ({
      ok: true,
      json: async () => ({ removed: false, title_reset: false }),
    });
    await renderWith(WITH_RECORD);
    fireEvent.click(actionIn("last answer", DELETE));
    await waitFor(() => expect(retracts).toEqual(["turn-13"]));
    await waitFor(() => expect(getSnapshot("7").takingBack).toBeNull());
    await act(async () => {});
    expect(box().value).toBe("");
    expect(screen.queryAllByTestId("composer-image")).toHaveLength(0);
  });

  it("on a last message without an answer, says it deletes that message", async () => {
    await renderWith([user(11, "first"), answer(12, "first answer"), user(13, "unanswered")]);
    const button = actionIn("unanswered", DELETE_MESSAGE);
    expect(button).toBeTruthy();
    expect(button.textContent).toBe("Delete");
    expect(button.getAttribute("title")).toBe(DELETE_MESSAGE);
  });

  it("repeated, it unpicks the conversation from the end", async () => {
    await renderWith(WITH_RECORD);
    rows = WITH_RECORD.slice(0, 2);
    fireEvent.click(actionIn("last answer", DELETE));
    await waitFor(() => expect(screen.queryByText("last answer")).toBeNull());
    expect(actionIn("first answer", DELETE)).toBeTruthy();
    fireEvent.click(actionIn("first answer", DELETE));
    await waitFor(() => expect(retracts).toEqual(["turn-13", "turn-11"]));
  });
});

describe("the Summary separator", () => {
  const separatorEvent = (extra) => ({
    t: "compaction",
    phase: "done",
    summarized: 2,
    reason: "length",
    summary: "S",
    ...extra,
  });
  const LABEL =
    "2 earlier messages were summarized to keep the conversation within the model's context";

  it("sits above the first message the last compaction kept, not on its answer", async () => {
    await renderWith([
      user(11, "first", { summarized: true }),
      answer(12, "first answer", { summarized: true }),
      user(13, "kept"),
      answer(14, "kept answer", { trace: [separatorEvent({ kept_from: "turn-13" })] }),
    ]);
    const separators = screen.getAllByText(LABEL);
    expect(separators).toHaveLength(1);
    expect(rowOf("kept").contains(separators[0])).toBe(true);
    expect(rowOf("kept answer").contains(separators[0])).toBe(false);
    // Above the message's bubble.
    const keptBubble = within(rowOf("kept")).getByText("kept");
    expect(
      separators[0].compareDocumentPosition(keptBubble) & Node.DOCUMENT_POSITION_FOLLOWING
    ).toBeTruthy();
  });

  it("stays on its answer when kept_from names nothing on screen", async () => {
    await renderWith([
      user(11, "first"),
      answer(12, "first answer", { trace: [separatorEvent({})] }),
    ]);
    expect(rowOf("first answer").contains(screen.getByText(LABEL))).toBe(true);
  });

  it("only the last compaction moves", async () => {
    await renderWith([
      user(11, "first"),
      answer(12, "first answer", { trace: [separatorEvent({ kept_from: "turn-11" })] }),
      user(13, "kept"),
      answer(14, "kept answer", {
        trace: [separatorEvent({ kept_from: "turn-13", summarized: 3 })],
      }),
    ]);
    // The earlier one is where it was drawn; the last one above its kept message.
    expect(rowOf("first answer").contains(screen.getByText(LABEL))).toBe(true);
    const last = screen.getByText(LABEL.replace("2 earlier", "3 earlier"));
    expect(rowOf("kept").contains(last)).toBe(true);
  });
});
