// @vitest-environment jsdom
import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import "../i18n";

// Cloud models (#901) in the places that show a model: one list, one heading per
// place, a provider that does not answer greyed, and what leaves the computer said.

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), patch: vi.fn(), delete: vi.fn() }));
vi.mock("../services/api/client", () => ({
  default: api,
  apiClient: api,
  tracedFetch: vi.fn(),
}));

import ConversationHeader from "./ConversationHeader";
import HomeModelLine from "./HomeModelLine";
import ModelPicker from "./ModelPicker";
import ModelPopup from "./modals/ModelPopup";
import RecentConversations from "./RecentConversations";
import { forgetReachability, withCloudModels } from "../utils/cloudModels";
import { offeredModels } from "../utils/modelWeights";

const INSTALLED = [{ id: 1, name: "Gemma 4 E4B" }];
const PICKER = [
  {
    id: 7,
    name: "Anthropic",
    protocol: "anthropic",
    reach: "internet",
    reachable: null,
    models: [
      { id: 11, name: "Mock Large", in_picker: true, supports_tools: true },
      { id: 12, name: "Mock Small", in_picker: false, supports_tools: true },
    ],
  },
  {
    id: 8,
    name: "Office",
    protocol: "openai",
    reach: "network",
    reachable: null,
    models: [{ id: 21, name: "Gemma 4 E4B", in_picker: true, supports_tools: false }],
  },
];

const available = () => withCloudModels(api.get("/llms/local"));

let answers;
beforeEach(() => {
  answers = [
    { id: 7, reachable: true },
    { id: 8, reachable: false },
  ];
  api.get.mockImplementation(async (path) => (path === "/llms/local" ? INSTALLED : PICKER));
  api.post.mockImplementation(async () => answers);
});
afterEach(() => {
  cleanup();
  vi.clearAllMocks();
  forgetReachability();
});

const openPicker = async (props = {}) => {
  const models = await available();
  const onPick = vi.fn();
  render(
    <ModelPicker modelName="Gemma 4 E4B" models={models} currentId={1} onPick={onPick} {...props} />
  );
  fireEvent.click(screen.getByRole("button", { name: "Gemma 4 E4B" }));
  return onPick;
};

describe("the models a conversation can run on", () => {
  it("list an assistant on a cloud model with its provider's, after those that run here", async () => {
    const provider = { id: 7, name: "Anthropic", protocol: "anthropic", reach: "internet" };
    const assistant = { id: 0, name: "Docs", is_attached_to_kb: true, provider };
    api.get.mockImplementation(async (path) =>
      path === "/llms/local" ? [assistant, ...INSTALLED] : PICKER
    );
    expect((await available()).map((m) => m.id)).toEqual([1, 0, 11, 12, 21]);
  });

  it("are the installed ones, then each provider's; one switched off is not offered", async () => {
    const models = await available();
    expect(models.map((m) => m.id)).toEqual([1, 11, 12, 21]);
    expect(offeredModels(models).map((m) => m.id)).toEqual([1, 11, 21]);
    expect(models[1].provider).toEqual({
      id: 7,
      name: "Anthropic",
      protocol: "anthropic",
      reach: "internet",
    });
  });

  it("are still the installed ones when the providers cannot be read", async () => {
    api.get.mockImplementation(async (path) => {
      if (path === "/llms/local") return INSTALLED;
      throw new Error("down");
    });
    expect(await available()).toEqual(INSTALLED);
  });
});

describe("the model picker", () => {
  it("has one heading per place and greys a provider that does not answer", async () => {
    const onPick = await openPicker();
    await screen.findByText("unreachable");
    const groups = screen.getAllByRole("group");
    expect(groups.map((g) => within(g).getAllByRole("option").length)).toEqual([1, 1, 1]);
    expect(screen.getAllByTestId("model-section").map((s) => s.textContent)).toEqual([
      "On this computer",
      "Anthropic",
      "Officeunreachable",
    ]);
    const away = within(screen.getAllByRole("group")[2]).getByRole("option");
    expect(away.getAttribute("aria-disabled")).toBe("true");
    fireEvent.click(away);
    expect(onPick).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("option", { name: "Mock Large" }));
    expect(onPick.mock.calls[0][0].id).toBe(11);
  });

  it("moves with the keys over what can be picked only", async () => {
    const onPick = await openPicker();
    await screen.findByText("unreachable");
    const list = screen.getByRole("listbox");
    fireEvent.keyDown(list, { key: "End" });
    fireEvent.keyDown(list, { key: "Enter" });
    expect(onPick.mock.calls[0][0].id).toBe(11);
  });

  it("asks nothing and has no heading without a provider", () => {
    render(
      <ModelPicker modelName="Gemma 4 E4B" models={INSTALLED} currentId={1} onPick={vi.fn()} />
    );
    fireEvent.click(screen.getByRole("button"));
    expect(screen.queryByTestId("model-section")).toBeNull();
    expect(api.post).not.toHaveBeenCalled();
  });

  it("is the same list in the Model popup", async () => {
    const onPick = vi.fn();
    const models = await available();
    render(<ModelPopup isOpen onClose={vi.fn()} models={models} currentId={1} onPick={onPick} />);
    await screen.findByText("unreachable");
    const [, away] = screen.getAllByRole("button", { name: /Gemma 4 E4B/ });
    expect(away.disabled).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Mock Large" }));
    expect(onPick.mock.calls[0][0].id).toBe(11);
  });
});

describe("what leaves the computer", () => {
  const provider = (reach) => ({ id: 7, name: "Anthropic", protocol: "anthropic", reach });
  const header = (reach) =>
    render(
      <ConversationHeader
        modelName="Mock Large"
        provider={reach ? provider(reach) : null}
        models={INSTALLED}
        onPickModel={vi.fn()}
        onOpenSettings={vi.fn()}
      />
    );

  it("is said at the top of the conversation, excerpts and memories included", () => {
    header("internet");
    expect(screen.getByTestId("conversation-provider").textContent).toBe("Anthropic");
    const line = screen.getByTestId("conversation-leaves").textContent;
    expect(line).toContain("This whole conversation goes to Anthropic");
    expect(line).toContain("memories");
    expect(line).toContain("excerpts");
  });

  it("is not said of a model of this computer, nor of a server on it", () => {
    header(null);
    expect(screen.queryByTestId("conversation-provider")).toBeNull();
    cleanup();
    header("computer");
    expect(screen.getByTestId("conversation-provider")).toBeTruthy();
    expect(screen.queryByTestId("conversation-leaves")).toBeNull();
  });

  it("shows under the home page's composer", () => {
    render(
      <HomeModelLine
        modelName="Mock Large"
        provider={provider("internet")}
        models={INSTALLED}
        onPickModel={vi.fn()}
        onOpenEffort={vi.fn()}
        onOpenSettings={vi.fn()}
      />
    );
    expect(screen.getByTestId("home-model-place").textContent).toBe("Anthropic");
  });

  it("marks its conversations in Recents", async () => {
    render(
      <MemoryRouter>
        <RecentConversations
          items={[
            { id: 1, name: "Sky", provider: { name: "Anthropic", reach: "internet" } },
            { id: 2, name: "Sea", provider: null },
            { id: 3, name: "Sun", provider: { name: "Ollama", reach: "computer" } },
          ]}
        />
      </MemoryRouter>
    );
    await waitFor(() => screen.getByText("Sea"));
    expect(screen.getAllByTestId("conversation-row-cloud").map((e) => e.title)).toEqual([
      "Goes to Anthropic",
    ]);
  });
});
