// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, act } from "@testing-library/react";

// Every overlay that takes the screen is a modal dialog for the page behind it
// (role="dialog", aria-modal) and closes on Escape, marking the key handled:
// the Stop gesture of a conversation (Escape while an answer is written) never
// acts on a key meant for an overlay.

vi.mock("../../services/api/client", () => ({
  default: { get: vi.fn(async () => []) },
  apiClient: { get: vi.fn(async () => []) },
  tracedFetch: vi.fn(async () => ({ ok: true, json: async () => [] })),
}));
vi.mock("react-router-dom", () => ({ useNavigate: () => vi.fn() }));

import ErrorModal from "./ErrorModal";
import ConfirmationModal from "./ConfirmationModal";
import DeleteModelModal from "./DeleteModelModal";
import ComingSoonModal from "./ComingSoonModal";
import CustomizePromptModal from "./CustomizePromptModal";
import MessageModal from "./MessageModal";
import WelcomeModal from "./WelcomeModal";
import ModelInfoModal from "./ModelInfoModal";
import LoadingPopup from "../LoadingPopup";
import ChatCollapsibleSection from "../ChatCollapsibleSection";

afterEach(cleanup);

const escape = () => {
  const event = new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true });
  act(() => {
    document.body.dispatchEvent(event);
  });
  return event;
};

const cases = [
  ["ErrorModal", (close) => <ErrorModal errorMessage="Something broke" onClose={close} />],
  [
    "ConfirmationModal",
    (close) => <ConfirmationModal text="Sure?" isOpen onConfirm={() => {}} onCancel={close} />,
  ],
  [
    "DeleteModelModal",
    (close) => (
      <DeleteModelModal
        isOpen
        model={{ id: 1, name: "m", llm_name: "m" }}
        onConfirm={() => {}}
        onCancel={close}
        dependents={{ assistants: [], total_conversation_count: 0 }}
      />
    ),
  ],
  [
    "ComingSoonModal",
    (close) => <ComingSoonModal showComingSoonModal featureName="x" onClose={close} />,
  ],
  [
    "CustomizePromptModal",
    (close) => <CustomizePromptModal isOpen onClose={close} customPrompt="" onSave={() => {}} />,
  ],
  ["MessageModal", (close) => <MessageModal isOpen title="T" message="M" onClose={close} />],
  ["WelcomeModal", (close) => <WelcomeModal isOpen onClose={close} hardwareInfo={null} loading />],
  ["LoadingPopup", (close) => <LoadingPopup show loading onClose={close} />],
  [
    "ModelInfoModal",
    (close) => (
      <ModelInfoModal
        isOpen
        onClose={close}
        modelInfo={{ id: "org/m", name: "m" }}
        onDownload={() => {}}
      />
    ),
  ],
];

describe("overlays are modal dialogs that close on Escape", () => {
  it.each(cases)("%s", (_name, ui) => {
    const close = vi.fn();
    render(ui(close));
    const dialog = document.querySelector("[role='dialog'][aria-modal='true']");
    expect(dialog).not.toBeNull();
    const event = escape();
    expect(close).toHaveBeenCalledTimes(1);
    expect(event.defaultPrevented).toBe(true);
  });

  it("the sidebar's delete confirmation", () => {
    render(
      <ChatCollapsibleSection
        title="Previous Chats"
        items={[{ id: "7", name: "My chat" }]}
        onDelete={() => {}}
      />
    );
    expect(document.querySelector("[role='dialog']")).toBeNull();
    fireEvent.click(screen.getByLabelText("Delete conversation"));
    expect(document.querySelector("[role='dialog'][aria-modal='true']")).not.toBeNull();

    const event = escape();

    expect(event.defaultPrevented).toBe(true);
    expect(document.querySelector("[role='dialog']")).toBeNull();
  });
});
