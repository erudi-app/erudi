// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, act, within, waitFor } from "@testing-library/react";

// The conversation settings window (/config, #609, and the header's settings
// icon): its Model section (the picker and the Unload button), then every
// adjustable value of the conversation, each saved as it changes through the
// shared settings hook (no Apply). The window is driven here with the real
// hook so the requests it makes are the ones the app makes.

const { patchMock, putMock, getMock, postMock } = vi.hoisted(() => ({
  patchMock: vi.fn(),
  putMock: vi.fn(),
  getMock: vi.fn(),
  postMock: vi.fn(),
}));

vi.mock("../../services/api/client", () => ({
  default: { patch: patchMock, put: putMock, get: getMock, post: postMock },
  apiClient: { patch: patchMock, put: putMock, get: getMock, post: postMock },
}));
vi.mock("react-router-dom", () => ({ useNavigate: () => vi.fn() }));

import ConfigPopup from "./ConfigPopup.jsx";
import ConfigGlobalPopup from "./ConfigGlobalPopup.jsx";
import EffortPopup from "./EffortPopup.jsx";
import useConversationSettings from "../../shared/hooks/useConversationSettings";

const CONVERSATION = {
  id: 7,
  llm_id: 1,
  reasoning_effort: "medium",
  temperature: 0.7,
  top_p: 0.8,
  compaction_threshold: 80,
  web_search_enabled: false,
  custom_prompt: "Be brief",
};

const TOOL_MODEL = {
  id: 1,
  name: "Qwen3-4B",
  supports_tools: true,
  supports_tools_wire: true,
  sampling_defaults: { temperature: 0.6, top_p: 0.95, source: "base_generation_config" },
};

const OTHER_MODEL = { id: 2, name: "Gemma-3-4B" };
const MODELS = [TOOL_MODEL, OTHER_MODEL];

let hookRef;

function Harness({
  Popup = ConfigPopup,
  model = TOOL_MODEL,
  conversation = CONVERSATION,
  onClose = () => {},
  id = 7,
  ...rest
}) {
  const settings = useConversationSettings(id);
  React.useEffect(() => {
    hookRef = settings;
  });
  React.useEffect(() => {
    if (conversation) settings.adopt(conversation);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <Popup
      isOpen
      onClose={onClose}
      settings={settings}
      model={model}
      models={MODELS}
      onPickModel={() => {}}
      {...rest}
    />
  );
}

// /config as the page opens it: Escape and the close button really close it.
function ClosingHarness() {
  const [open, setOpen] = React.useState(true);
  const settings = useConversationSettings(7);
  React.useEffect(() => {
    hookRef = settings;
  });
  React.useEffect(() => {
    settings.adopt(CONVERSATION);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <>
      <span data-testid="open">{String(open)}</span>
      <ConfigPopup
        isOpen={open}
        onClose={() => setOpen(false)}
        settings={settings}
        model={TOOL_MODEL}
        models={MODELS}
        onPickModel={() => {}}
      />
    </>
  );
}

beforeEach(() => {
  patchMock.mockReset();
  putMock.mockReset();
  getMock.mockReset();
  postMock.mockReset();
  patchMock.mockImplementation(async (_p, body) => ({ ...CONVERSATION, ...body }));
  getMock.mockImplementation(async (path) =>
    path.startsWith("/mcp/") ? { servers: [] } : undefined
  );
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

const settle = () => act(async () => {});

describe("ConfigPopup", () => {
  it("shows every value of the conversation, with a subtitle, no Apply and no Max Tokens", async () => {
    render(<Harness />);
    await settle();
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByText("Conversation settings")).toBeTruthy();
    expect(
      within(dialog).getByText(
        "Changes are saved as you make them and apply from the next message."
      )
    ).toBeTruthy();
    expect(
      screen.getByRole("slider", { name: "Reasoning effort" }).getAttribute("aria-valuetext")
    ).toBe("Medium");
    expect(screen.getByRole("switch", { name: "Web search" }).getAttribute("aria-checked")).toBe(
      "false"
    );
    expect(screen.getByRole("slider", { name: "Creativity" }).value).toBe("0.7");
    expect(screen.getByRole("slider", { name: "Creativity" }).max).toBe("2");
    expect(screen.getByRole("slider", { name: "Diversity" }).value).toBe("0.8");
    expect(screen.getByRole("slider", { name: "Diversity" }).max).toBe("1");
    expect(screen.getByRole("combobox", { name: "Compaction threshold" }).value).toBe("80");
    expect(screen.getByRole("textbox", { name: "Custom instructions" }).value).toBe("Be brief");
    expect(screen.queryByRole("button", { name: /apply/i })).toBeNull();
    expect(screen.queryByText(/max tokens/i)).toBeNull();
  });

  it("carries a ? help button next to each field", async () => {
    render(<Harness />);
    await settle();
    for (const field of [
      "Model",
      "Reasoning effort",
      "Web search",
      "Creativity",
      "Diversity",
      "Compaction threshold",
      "Custom instructions",
    ]) {
      expect(screen.getByRole("button", { name: `Help: ${field}` })).toBeTruthy();
    }
  });

  it("offers 50 % to 90 % in steps of 5", async () => {
    render(<Harness />);
    await settle();
    const values = Array.from(
      screen.getByRole("combobox", { name: "Compaction threshold" }).options
    ).map((o) => Number(o.value));
    expect(values).toEqual([50, 55, 60, 65, 70, 75, 80, 85, 90]);
  });

  it("labels the five effort notches", async () => {
    render(<Harness />);
    await settle();
    for (const label of ["None", "Low", "Medium", "High", "Extra high"]) {
      expect(screen.getAllByText(label).length).toBeGreaterThan(0);
    }
  });

  it("saves the effort, the switch and the threshold at once", async () => {
    render(<Harness />);
    await settle();
    fireEvent.change(screen.getByRole("slider", { name: "Reasoning effort" }), {
      target: { value: "4" },
    });
    fireEvent.click(screen.getByRole("switch", { name: "Web search" }));
    fireEvent.change(screen.getByRole("combobox", { name: "Compaction threshold" }), {
      target: { value: "65" },
    });
    await act(async () => hookRef.flush());
    expect(patchMock.mock.calls.map((c) => c[1])).toEqual([
      { reasoning_effort: "xhigh" },
      { web_search_enabled: true },
      { compaction_threshold: 65 },
    ]);
  });

  it("saves the sliders 300 ms after they stop", async () => {
    vi.useFakeTimers();
    render(<Harness />);
    await settle();
    fireEvent.change(screen.getByRole("slider", { name: "Creativity" }), {
      target: { value: "1.5" },
    });
    fireEvent.change(screen.getByRole("slider", { name: "Diversity" }), {
      target: { value: "0.4" },
    });
    expect(patchMock).not.toHaveBeenCalled();
    await act(async () => {
      vi.advanceTimersByTime(300);
    });
    expect(patchMock).toHaveBeenCalledWith("/conversations/7", { temperature: 1.5, top_p: 0.4 });
  });

  it("saves the instructions on Save, an empty text included", async () => {
    render(<Harness />);
    await settle();
    const editor = screen.getByRole("textbox", { name: "Custom instructions" });
    fireEvent.change(editor, { target: { value: "" } });
    fireEvent.click(screen.getByRole("button", { name: "Save instructions" }));
    await act(async () => hookRef.flush());
    expect(patchMock).toHaveBeenCalledWith("/conversations/7", { custom_prompt: "" });
  });

  it("saves edited instructions when the editor loses the focus", async () => {
    render(<Harness />);
    await settle();
    const editor = screen.getByRole("textbox", { name: "Custom instructions" });
    fireEvent.change(editor, { target: { value: "Answer in French" } });
    fireEvent.blur(editor);
    await act(async () => hookRef.flush());
    expect(patchMock).toHaveBeenCalledWith("/conversations/7", {
      custom_prompt: "Answer in French",
    });
  });

  it("does not save unchanged instructions on blur", async () => {
    render(<Harness />);
    await settle();
    fireEvent.blur(screen.getByRole("textbox", { name: "Custom instructions" }));
    await act(async () => hookRef.flush());
    expect(patchMock).not.toHaveBeenCalled();
  });

  it("saves edited instructions once when the popup really closes (Escape)", async () => {
    render(<ClosingHarness />);
    await settle();
    const editor = screen.getByRole("textbox", { name: "Custom instructions" });
    fireEvent.change(editor, { target: { value: "Be terse" } });
    fireEvent.keyDown(editor, { key: "Escape" });
    await waitFor(() => expect(screen.getByTestId("open").textContent).toBe("false"));
    // The exiting editor (its last props) still blurs as the focus goes back.
    fireEvent.blur(editor);
    await act(async () => hookRef.flush());
    expect(patchMock).toHaveBeenCalledTimes(1);
    expect(patchMock).toHaveBeenCalledWith("/conversations/7", { custom_prompt: "Be terse" });
  });

  it("saves once when the editor blurs and then the popup closes", async () => {
    render(<ClosingHarness />);
    await settle();
    const editor = screen.getByRole("textbox", { name: "Custom instructions" });
    fireEvent.change(editor, { target: { value: "Be terse" } });
    fireEvent.blur(editor);
    fireEvent.keyDown(document.body, { key: "Escape" });
    await waitFor(() => expect(screen.getByTestId("open").textContent).toBe("false"));
    await act(async () => hookRef.flush());
    expect(patchMock).toHaveBeenCalledTimes(1);
  });

  it("puts a control back and says so when its save fails", async () => {
    patchMock.mockRejectedValueOnce(new Error("offline"));
    render(<Harness />);
    await settle();
    fireEvent.change(screen.getByRole("combobox", { name: "Compaction threshold" }), {
      target: { value: "50" },
    });
    await act(async () => hookRef.flush());
    expect(screen.getByRole("combobox", { name: "Compaction threshold" }).value).toBe("80");
    expect(screen.getByRole("alert").textContent).toBe("Your change could not be saved.");
  });

  it("disables web search for a model that cannot use tools, and its help says why", async () => {
    render(<Harness model={{ ...TOOL_MODEL, supports_tools: false }} />);
    await settle();
    expect(screen.getByRole("switch", { name: "Web search" }).disabled).toBe(true);
    const help = screen.getByRole("button", { name: "Help: Web search" });
    expect(document.getElementById(help.getAttribute("aria-describedby")).textContent).toBe(
      "This model can't use tools, so web search isn't available for it."
    );
  });

  it("disables web search for a model whose tool calls are not verified yet", async () => {
    render(<Harness model={{ ...TOOL_MODEL, supports_tools_wire: null }} />);
    await settle();
    expect(screen.getByRole("switch", { name: "Web search" }).disabled).toBe(true);
    const help = screen.getByRole("button", { name: "Help: Web search" });
    expect(document.getElementById(help.getAttribute("aria-describedby")).textContent).toBe(
      "This model hasn't been verified to run tools yet, so web search stays off for it."
    );
  });

  // #570: which flags gate web search (the backend's exact gate) is
  // webSearchUnavailabilityReason's table, utils/modelCapabilities.test.js; the
  // two cases above and the switch the save test clicks are the popup's wiring.
  it("keeps web search enabled when the model is unknown (orphaned)", async () => {
    render(<Harness model={null} />);
    await settle();
    expect(screen.getByRole("switch", { name: "Web search" }).disabled).toBe(false);
  });

  it("says when the publisher recommends no sampling, and only then", async () => {
    render(
      <Harness
        model={{
          ...TOOL_MODEL,
          sampling_defaults: { temperature: 0.2, top_p: 0.95, source: "none" },
        }}
      />
    );
    await settle();
    expect(
      screen.getByText(
        "No sampling recommendation from this model's publisher; neutral defaults applied."
      )
    ).toBeTruthy();
    cleanup();
    render(<Harness />);
    await settle();
    expect(screen.queryByText(/No sampling recommendation/)).toBeNull();
  });
});

describe("ConfigPopup's Model section", () => {
  it("comes first, naming the conversation's model in a picker", async () => {
    render(<Harness />);
    await settle();
    const section = screen.getByTestId("conversation-settings-model");
    const picker = within(section).getByTestId("conversation-settings-model-picker");
    expect(picker.textContent).toContain("Qwen3-4B");
    // Before Effort and every other field of the window.
    const effort = screen.getByRole("slider", { name: "Reasoning effort" });
    expect(section.compareDocumentPosition(effort) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("opens with the focus on the reasoning effort, as before the Model section came", async () => {
    // Opened once the conversation's values are in, as the page opens it.
    const { rerender } = render(<Harness isOpen={false} />);
    await settle();
    rerender(<Harness isOpen />);
    await waitFor(() =>
      expect(document.activeElement).toBe(screen.getByRole("slider", { name: "Reasoning effort" }))
    );
  });

  it("gives the focus back to the picker when its list closes by itself (another conversation)", async () => {
    const { rerender } = render(<Harness />);
    await settle();
    const picker = screen.getByTestId("conversation-settings-model-picker");
    fireEvent.click(picker);
    expect(document.activeElement).toBe(screen.getByRole("listbox"));
    act(() => hookRef.adopt({ ...CONVERSATION, llm_id: 2 }));
    rerender(<Harness model={OTHER_MODEL} />);
    expect(screen.queryByRole("listbox")).toBeNull();
    await waitFor(() => expect(document.activeElement).toBe(picker));
  });

  it("keeps the focus in the Model section when the picker locks while its list is open", async () => {
    const { rerender } = render(<Harness />);
    await settle();
    fireEvent.click(screen.getByTestId("conversation-settings-model-picker"));
    expect(document.activeElement).toBe(screen.getByRole("listbox"));
    rerender(<Harness modelLocked />);
    expect(screen.queryByRole("listbox")).toBeNull();
    // A disabled button cannot hold it: the section it sits in does.
    await waitFor(() =>
      expect(document.activeElement).toBe(screen.getByTestId("conversation-settings-model"))
    );
  });

  it("switches the model through the page's pick, offering the same models as the header", async () => {
    const onPickModel = vi.fn();
    render(<Harness onPickModel={onPickModel} />);
    await settle();
    fireEvent.click(screen.getByTestId("conversation-settings-model-picker"));
    const options = within(screen.getByRole("listbox"))
      .getAllByRole("option")
      .map((o) => o.textContent);
    expect(options).toEqual(["Qwen3-4BCurrent", "Gemma-3-4B"]);
    fireEvent.click(screen.getByRole("option", { name: "Gemma-3-4B" }));
    expect(onPickModel).toHaveBeenCalledWith(OTHER_MODEL);
    // The window stays open on its new values.
    expect(screen.getByRole("dialog")).toBeTruthy();
  });

  it("closes the picker's list on Escape without closing the window", async () => {
    const onClose = vi.fn();
    render(<Harness onClose={onClose} />);
    await settle();
    fireEvent.click(screen.getByTestId("conversation-settings-model-picker"));
    fireEvent.keyDown(screen.getByRole("listbox"), { key: "Escape" });
    expect(screen.queryByRole("listbox")).toBeNull();
    expect(onClose).not.toHaveBeenCalled();
  });

  it("locks the picker while the page locks the model", async () => {
    render(<Harness modelLocked />);
    await settle();
    expect(screen.getByTestId("conversation-settings-model-picker").disabled).toBe(true);
  });

  it("says to pick a model when the conversation has none", async () => {
    render(<Harness model={null} modelAttention />);
    await settle();
    expect(screen.getByTestId("conversation-settings-model-picker").textContent).toContain(
      "Please select a model"
    );
  });

  it("offers to unload the model in memory, and reads it again after", async () => {
    getMock.mockImplementation(async (path) =>
      path === "/llms/loaded" ? { llm_id: 1, name: "Qwen3-4B" } : undefined
    );
    postMock.mockResolvedValue({});
    render(<Harness />);
    await settle();
    const unload = await screen.findByTestId("conversation-settings-unload");
    expect(unload.textContent).toBe("Unload Qwen3-4B");
    expect(screen.getByTestId("conversation-settings-model").contains(unload)).toBe(true);
    getMock.mockImplementation(async () => null);
    fireEvent.click(unload);
    await waitFor(() =>
      expect(postMock).toHaveBeenCalledWith("/llms/loaded/unload", { llm_id: 1 })
    );
    await waitFor(() => expect(screen.queryByTestId("conversation-settings-unload")).toBeNull());
  });

  it("shows no Unload button when no model is in memory, and one once a model is", async () => {
    let answer;
    getMock.mockImplementation(
      (path) =>
        new Promise((resolve) => {
          if (path === "/llms/loaded") answer = resolve;
          else resolve(undefined);
        })
    );
    const { rerender } = render(<Harness unloadRefreshKey="a" />);
    await settle();
    // The read has answered "nothing loaded": no button, not even an empty one.
    await act(async () => answer(null));
    expect(screen.queryByTestId("conversation-settings-unload")).toBeNull();
    expect(screen.queryByRole("button", { name: /^Unload/ })).toBeNull();

    // The same window, read again once a model is in memory, shows it.
    rerender(<Harness unloadRefreshKey="b" />);
    await act(async () => answer({ llm_id: 1, name: "Qwen3-4B" }));
    expect(screen.getByTestId("conversation-settings-unload").textContent).toBe("Unload Qwen3-4B");
  });
});

describe("EffortPopup", () => {
  it("is the effort slider alone, saved at once", async () => {
    render(<Harness Popup={EffortPopup} />);
    await settle();
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getAllByRole("slider")).toHaveLength(1);
    expect(screen.getByRole("button", { name: "Help: Reasoning effort" })).toBeTruthy();
    fireEvent.change(screen.getByRole("slider", { name: "Reasoning effort" }), {
      target: { value: "0" },
    });
    await act(async () => hookRef.flush());
    expect(patchMock).toHaveBeenCalledWith("/conversations/7", { reasoning_effort: "none" });
  });
});

describe("ConfigGlobalPopup (/config global)", () => {
  it("shows a dash for a value not known yet, never a raw key, 0.00 or 0 %", async () => {
    render(<Harness Popup={ConfigGlobalPopup} conversation={null} />);
    await settle();
    await settle();
    const dialog = screen.getByRole("dialog");
    expect(dialog.textContent).not.toMatch(/chat:config/);
    expect(dialog.textContent).not.toMatch(/0\.00/);
    expect(dialog.textContent).not.toMatch(/0\s?%/);
    const dashes = Array.from(dialog.querySelectorAll("dd")).map((dd) => dd.textContent);
    expect(dashes.slice(0, 5)).toEqual(["\u2013", "\u2013", "\u2013", "\u2013", "\u2013"]);
    expect(putMock).not.toHaveBeenCalled();
  });

  it("saves the six values for the current model and names it", async () => {
    putMock.mockResolvedValue({});
    render(
      <Harness Popup={ConfigGlobalPopup} conversation={{ ...CONVERSATION, custom_prompt: "" }} />
    );
    await settle();
    await settle();
    expect(putMock).toHaveBeenCalledTimes(1);
    expect(putMock).toHaveBeenCalledWith("/llms/1/conversation_defaults", {
      reasoning_effort: "medium",
      temperature: 0.7,
      top_p: 0.8,
      compaction_threshold: 80,
      web_search_enabled: false,
      custom_prompt: "",
    });
    expect(screen.getByText("Saved as defaults for Qwen3-4B.")).toBeTruthy();
  });

  it("says when the defaults could not be saved, and retries", async () => {
    putMock.mockRejectedValueOnce(new Error("offline"));
    putMock.mockResolvedValueOnce({});
    render(<Harness Popup={ConfigGlobalPopup} />);
    await settle();
    await settle();
    expect(screen.getByRole("alert").textContent).toBe(
      "The defaults for Qwen3-4B could not be saved."
    );
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    await settle();
    expect(putMock).toHaveBeenCalledTimes(2);
    expect(screen.getByText("Saved as defaults for Qwen3-4B.")).toBeTruthy();
  });

  it("shows the conversation's Permissions section in a conversation, never on the draft", async () => {
    getMock.mockImplementation(async (path) =>
      path === "/conversations/7/permissions"
        ? { mode: null, effective_mode: "ask", rules: [], pending_approval_id: null }
        : null
    );
    const { unmount } = render(<Harness conversations={[{ id: 7 }]} />);
    await settle();
    const section = await screen.findByTestId("conversation-permissions");
    expect(within(section).getByText("Permissions")).toBeTruthy();
    await within(section).findByText("No rule of this conversation's own.");
    expect(
      within(section).getByTestId("conversation-permission-mode-ask").getAttribute("aria-pressed")
    ).toBe("true");
    unmount();

    render(<Harness />);
    await settle();
    expect(screen.queryByTestId("conversation-permissions")).toBeNull();
  });

  it("shows the draft's permission mode alone, from the global mode, carried by the creation", async () => {
    getMock.mockImplementation(async (path) =>
      path === "/permissions/" ? { mode: "auto", rules: [] } : null
    );
    render(<Harness id="draft" conversation={null} />);
    await settle();
    const section = await screen.findByTestId("conversation-permissions");
    expect(section.dataset.draft).toBe("true");
    await waitFor(() =>
      expect(
        within(section)
          .getByTestId("conversation-permission-mode-auto")
          .getAttribute("aria-pressed")
      ).toBe("true")
    );
    expect(within(section).queryByTestId("conversation-permission-rule")).toBeNull();
    expect(getMock).not.toHaveBeenCalledWith(
      expect.stringMatching(/\/conversations\/.*permissions/)
    );
    fireEvent.click(within(section).getByTestId("conversation-permission-mode-ask"));
    await settle();
    expect(hookRef.draftPermissionMode).toBe("ask");
    expect(hookRef.createPayload()).toMatchObject({ permission_mode: "ask" });
    expect(patchMock).not.toHaveBeenCalled();
  });
});
