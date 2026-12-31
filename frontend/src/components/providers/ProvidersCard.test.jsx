// @vitest-environment jsdom
import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import "../../i18n";

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), patch: vi.fn(), delete: vi.fn() }));
vi.mock("../../services/api/client", () => ({ default: api, apiClient: api }));

import ProvidersCard from "./ProvidersCard";
import { forgetReachability } from "../../utils/cloudModels";
import { keyPageFor } from "../../utils/providers";

// The shape the API client gives a refusal (services/api/client.js).
const refusal = (status, reason, type = "PROVIDER_REFUSED") =>
  Object.assign(new Error(`Error ${status}`), {
    status,
    reason: reason ?? null,
    detail: "An English sentence.",
    data: { success: false, error: { type, message: "An English sentence." } },
  });

const OFFICE = {
  id: 1,
  name: "Office",
  protocol: "openai",
  base_url: "http://192.168.1.20:11434/v1",
  reach: "network",
  has_key: true,
  key_hint: "sk-...4f2a",
  reachable: null,
  models_listed: 9,
  models_shown: 5,
  conversations: 2,
  assistants: 1,
};
const model = (id, more = {}) => ({
  id,
  model: `m-${id}`,
  name: `Model ${id}`,
  context_window: 128000,
  context_known: false,
  in_picker: id === 1,
  by_hand: false,
  ...more,
});

let providers;
let keyLocation;
beforeEach(() => {
  providers = [OFFICE];
  keyLocation = "system";
  api.get.mockImplementation(async (path) => {
    if (path === "/providers/") return { providers, key_location: keyLocation };
    const query = new URL(path, "http://x").searchParams;
    const models = [model(1), model(2, { by_hand: true })].filter((m) =>
      m.name.includes(query.get("q"))
    );
    return { models, total: 9, page: Number(query.get("page")), pages: 2 };
  });
  api.post.mockImplementation(async (path) =>
    path === "/providers/check" ? [{ id: 1, reachable: false }] : {}
  );
  api.patch.mockResolvedValue({});
  api.delete.mockResolvedValue(null);
});
afterEach(() => {
  cleanup();
  vi.resetAllMocks();
  forgetReachability();
});

const type = (testId, value) => fireEvent.change(screen.getByTestId(testId), { target: { value } });
const openForm = async () => {
  render(<ProvidersCard />);
  await screen.findByTestId("provider-row");
  fireEvent.click(screen.getByTestId("provider-add"));
};
const openRow = async () => {
  render(<ProvidersCard />);
  fireEvent.click(await screen.findByTestId("provider-toggle"));
  await screen.findAllByTestId("provider-model");
};

describe("ProvidersCard", () => {
  it("lists each provider with its address, the ends of its key and its state", async () => {
    render(<ProvidersCard />);
    const row = await screen.findByTestId("provider-row");
    expect(row.textContent).toContain("Office · OpenAI compatible");
    expect(row.textContent).toContain("http://192.168.1.20:11434/v1 · sk-...4f2a");
    await waitFor(() =>
      expect(screen.getByTestId("provider-state").textContent).toBe("Unreachable · 5 models shown")
    );
    // What leaves the computer is said before anything is added.
    expect(screen.getByText(/leaves your computer and goes to its provider/)).toBeTruthy();
  });

  it("adds a provider and opens its models", async () => {
    await openForm();
    fireEvent.click(screen.getByTestId("provider-protocol-anthropic"));
    type("provider-name", "Anthropic");
    type("provider-url", "https://api.anthropic.com");
    type("provider-key", "sk-ant-secret");
    expect(screen.getByTestId("provider-key").type).toBe("password");
    api.post.mockResolvedValueOnce({ ...OFFICE, id: 2, name: "Anthropic" });
    fireEvent.click(screen.getByTestId("provider-save"));
    await waitFor(() => expect(screen.getAllByTestId("provider-row")).toHaveLength(2));
    expect(api.post).toHaveBeenCalledWith("/providers/", {
      name: "Anthropic",
      protocol: "anthropic",
      base_url: "https://api.anthropic.com",
      key: "sk-ant-secret",
    });
    expect(screen.queryByTestId("provider-form")).toBeNull();
    expect(screen.getByTestId("provider-models")).toBeTruthy();
  });

  it("cannot be left while it saves: the change is under way", async () => {
    await openForm();
    type("provider-name", "X");
    type("provider-url", "https://api.example.com/v1");
    let answer;
    api.post.mockReturnValueOnce(new Promise((resolve, reject) => (answer = reject)));
    const cancel = screen.getByText("Cancel");
    expect(cancel.disabled).toBe(false);
    fireEvent.click(screen.getByTestId("provider-save"));
    expect(cancel.disabled).toBe(true);
    answer(refusal(422, "invalid_key"));
    await waitFor(() => expect(cancel.disabled).toBe(false));
  });

  it("says why a provider is refused and keeps what was typed", async () => {
    await openForm();
    type("provider-name", "X");
    type("provider-url", "http://api.example.com/v1");
    api.post.mockRejectedValueOnce(refusal(422, "http_on_the_internet"));
    fireEvent.click(screen.getByTestId("provider-save"));
    expect((await screen.findByTestId("provider-error")).textContent).toContain("https");
    expect(screen.getByTestId("provider-url").value).toBe("http://api.example.com/v1");
    api.post.mockRejectedValueOnce(refusal(409, null, "SECRET_STORE_LOCKED"));
    fireEvent.click(screen.getByTestId("provider-save"));
    await waitFor(() =>
      expect(screen.getByTestId("provider-error").textContent).toContain("credential store")
    );
  });

  it("tests what is typed, and forgets the answer once it changes", async () => {
    await openForm();
    type("provider-url", "https://api.example.com/v1");
    api.post.mockResolvedValueOnce({ result: "ok", models: 6, detail: null });
    fireEvent.click(screen.getByTestId("provider-test"));
    const result = screen.getByTestId("provider-test-result");
    await waitFor(() => expect(result.textContent).toBe("Connected: 6 chat models"));
    type("provider-key", "sk-other");
    expect(result.textContent).toBe("");
    api.post.mockResolvedValueOnce({ result: "cloud_key_refused", models: null, detail: "No" });
    fireEvent.click(screen.getByTestId("provider-test"));
    await waitFor(() => expect(result.textContent).toContain("The key is refused"));
  });

  it("says where the key is kept, in the store or in Erudi's file", async () => {
    await openForm();
    expect(screen.getByTestId("provider-key-location").textContent).toContain("Keychain");
    cleanup();
    keyLocation = "file";
    await openForm();
    expect(screen.getByTestId("provider-key-location").textContent).toContain(
      "only your account can read"
    );
  });

  it("edits without asking for the key again, unless the address leads elsewhere", async () => {
    render(<ProvidersCard />);
    fireEvent.click(await screen.findByTestId("provider-menu"));
    fireEvent.click(screen.getByTestId("provider-edit"));
    expect(screen.queryByTestId("provider-protocol-openai")).toBeNull();
    type("provider-url", "http://192.168.1.30:11434/v1");
    api.patch.mockRejectedValueOnce(refusal(409, "key_needed_again"));
    fireEvent.click(screen.getByTestId("provider-save"));
    expect((await screen.findByTestId("provider-error")).textContent).toContain("another server");
    expect(api.patch).toHaveBeenCalledWith("/providers/1", {
      name: "Office",
      base_url: "http://192.168.1.30:11434/v1",
    });
  });

  it("deletes after saying how many conversations use it", async () => {
    render(<ProvidersCard />);
    fireEvent.click(await screen.findByTestId("provider-menu"));
    fireEvent.click(screen.getByTestId("provider-delete"));
    const dialog = await screen.findByText(/2 conversations use this provider/);
    expect(dialog.textContent).toContain("1 knowledge-base assistant uses one of its models");
    fireEvent.click(screen.getByTestId("provider-delete-dialog-confirm"));
    await waitFor(() => expect(screen.queryByTestId("provider-row")).toBeNull());
    expect(api.delete).toHaveBeenCalledWith("/providers/1");
  });
});

describe("the models of a provider", () => {
  it("are switched one by one, the count following", async () => {
    await openRow();
    fireEvent.click(screen.getByRole("switch", { name: "Model 2 in the model picker" }));
    await waitFor(() =>
      expect(screen.getByTestId("provider-state").textContent).toContain("6 models shown")
    );
    expect(api.patch).toHaveBeenCalledWith("/providers/1/models/2", { in_picker: true });
  });

  it("go back to what is saved when a switch fails", async () => {
    await openRow();
    api.patch.mockRejectedValueOnce(refusal(500, null, "INTERNAL_SERVER_ERROR"));
    fireEvent.click(screen.getByRole("switch", { name: "Model 1 in the model picker" }));
    await screen.findByRole("alert");
    await waitFor(() =>
      expect(
        screen.getByRole("switch", { name: "Model 1 in the model picker" }).ariaChecked ??
          screen
            .getByRole("switch", { name: "Model 1 in the model picker" })
            .getAttribute("aria-checked")
      ).toBe("true")
    );
  });

  it("are searched and paged", async () => {
    await openRow();
    fireEvent.click(screen.getByTestId("pager-next"));
    await waitFor(() => expect(api.get).toHaveBeenCalledWith("/providers/1/models?q=&page=2"));
    type("provider-models-search", "Model 2");
    await waitFor(() =>
      expect(api.get).toHaveBeenCalledWith("/providers/1/models?q=Model+2&page=1")
    );
    await waitFor(() => expect(screen.getAllByTestId("provider-model")).toHaveLength(1));
  });

  it("have a window the user can set", async () => {
    await openRow();
    expect(screen.getAllByText("128K tokens (assumed)")).toHaveLength(2);
    fireEvent.click(screen.getByRole("button", { name: "Change the context window of Model 1" }));
    const field = screen.getByRole("spinbutton");
    fireEvent.change(field, { target: { value: "8192" } });
    field.focus();
    fireEvent.keyDown(field, { key: "Enter" });
    await waitFor(() =>
      expect(api.patch).toHaveBeenCalledWith("/providers/1/models/1", { context_window: 8192 })
    );
  });

  it("are added by their identifier, and those only can be removed", async () => {
    await openRow();
    type("provider-model-id", "hidden-model");
    fireEvent.click(screen.getByTestId("provider-model-add"));
    await waitFor(() =>
      expect(api.post).toHaveBeenCalledWith("/providers/1/models", { model: "hidden-model" })
    );
    expect(screen.queryByRole("button", { name: "Remove Model 1" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Remove Model 2" }));
    await waitFor(() => expect(api.delete).toHaveBeenCalledWith("/providers/1/models/2"));
  });
});

it("knows where a key is created from the address, whatever the path", () => {
  expect(keyPageFor("https://api.openai.com/v1")).toContain("platform.openai.com");
  expect(keyPageFor("https://api.example.com/v1")).toBeNull();
  expect(keyPageFor("https://")).toBeNull();
});
