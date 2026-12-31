// @vitest-environment jsdom
import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import "../../i18n";
import en from "../../locales/en/skills.json";

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), patch: vi.fn(), delete: vi.fn() }));
vi.mock("../../services/api/client", () => ({ default: api }));

import SkillsSettingsCard from "./SkillsSettingsCard";
import { apiErrorDetail, apiErrorReason } from "../../utils/apiErrors";

const skill = (name, more = {}) => ({
  name,
  description: `Does ${name}`,
  origin: "imported",
  enabled: true,
  problem: null,
  files: 1,
  scripts: 0,
  ...more,
});
// What the API client throws: the reason, the backend's sentence, the whole body.
const refusal = (status, detail) => {
  const data = { success: false, error: { type: "REFUSED", message: "In English.", detail } };
  return Object.assign(new Error("The request failed."), {
    status,
    code: `HTTP_${status}`,
    data,
    reason: apiErrorReason(data),
    detail: apiErrorDetail(data),
  });
};

let items;
const row = (name) => screen.getAllByTestId("skill-row").find((r) => r.dataset.skill === name);

beforeEach(() => {
  items = [
    skill("skill-creator", { origin: "built_in", files: 6 }),
    skill("report", { origin: "conversation", files: 3, scripts: 1 }),
    skill("empty", { origin: "added", problem: "no_skill_md", description: "" }),
  ];
  Object.values(api).forEach((mock) => mock.mockReset());
  api.get.mockImplementation(async () => ({ items }));
  window.electron = { openDirectory: vi.fn(async () => "/from/report") };
  window.skillsAPI = { openFolder: vi.fn(async () => true), pickZip: vi.fn(async () => "/a.zip") };
});
afterEach(() => {
  cleanup();
  delete window.electron;
  delete window.skillsAPI;
});

const shown = async () => {
  render(<SkillsSettingsCard />);
  await screen.findAllByTestId("skill-row");
};
const choose = async (from) => {
  fireEvent.click(screen.getByTestId("skill-import"));
  fireEvent.click(screen.getByTestId(`skill-import-${from}`));
};

describe("the Skills card", () => {
  it("lists each skill with its origin, its files and its switch", async () => {
    await shown();
    expect(row("skill-creator").textContent).toContain("Built into Erudi");
    expect(row("report").textContent).toContain("Created in a conversation");
    expect(row("report").textContent).toContain("3 files");
    expect(row("report").textContent).toContain("1 script");
    expect(within(row("report")).getByRole("switch").getAttribute("aria-checked")).toBe("true");
    // The built-in one says what it does in the interface language, not its
    // SKILL.md's words for the model; the others say it in their own.
    expect(row("skill-creator").textContent).toContain(en.builtIn["skill-creator"]);
    expect(row("skill-creator").textContent).not.toContain("Does skill-creator");
    expect(row("report").textContent).toContain("Does report");
    // The built-in one is switched off, never deleted.
    expect(within(row("skill-creator")).queryByTestId("skill-delete")).toBeNull();
  });

  it("says why a folder is no skill, without a switch", async () => {
    await shown();
    expect(row("empty").textContent).toContain("SKILL.md");
    expect(within(row("empty")).queryByRole("switch")).toBeNull();
    expect(within(row("empty")).getByTestId("skill-delete")).toBeTruthy();
  });

  it("switches one, and puts it back when it cannot be saved", async () => {
    await shown();
    api.patch.mockImplementation(async (_path, { enabled }) => ({ ...items[1], enabled }));
    fireEvent.click(within(row("report")).getByRole("switch"));
    expect(api.patch).toHaveBeenCalledWith("/skills/report", { enabled: false });
    await waitFor(() =>
      expect(within(row("report")).getByRole("switch").getAttribute("aria-checked")).toBe("false")
    );
    api.patch.mockRejectedValue(refusal(500));
    fireEvent.click(within(row("report")).getByRole("switch"));
    expect((await screen.findByRole("alert")).textContent).toBeTruthy();
    expect(within(row("report")).getByRole("switch").getAttribute("aria-checked")).toBe("false");
  });

  it("imports a folder or a zip, and nothing when the dialog is closed", async () => {
    await shown();
    api.post.mockResolvedValue(skill("report"));
    await choose("folder");
    await waitFor(() =>
      expect(api.post).toHaveBeenCalledWith("/skills/import", {
        path: "/from/report",
        replace: false,
      })
    );
    await choose("zip");
    await waitFor(() => expect(api.post.mock.calls[1][1].path).toBe("/a.zip"));
    window.skillsAPI.pickZip.mockResolvedValue(undefined);
    await choose("zip");
    await waitFor(() => expect(window.skillsAPI.pickZip).toHaveBeenCalledTimes(2));
    expect(api.post).toHaveBeenCalledTimes(2);
  });

  it("asks before it replaces an installed one", async () => {
    await shown();
    api.post.mockRejectedValueOnce(refusal(409, { reason: "already_installed", name: "report" }));
    await choose("folder");
    const confirm = await screen.findByTestId("skill-replace-dialog-confirm");
    expect(screen.getByText(/report.*Trash/)).toBeTruthy();
    api.post.mockResolvedValueOnce(skill("report"));
    fireEvent.click(confirm);
    await waitFor(() =>
      expect(api.post).toHaveBeenLastCalledWith("/skills/import", {
        path: "/from/report",
        replace: true,
      })
    );
  });

  it("asks before one stands for the built-in skill, as the agent's card does", async () => {
    await shown();
    api.post.mockRejectedValueOnce(refusal(409, { reason: "built_in", name: "skill-creator" }));
    await choose("zip");
    await screen.findByTestId("skill-replace-dialog-confirm");
    expect(screen.getByText(/skill-creator.*instead of the one built into Erudi/)).toBeTruthy();
    expect(screen.queryByText(/goes to the Trash/)).toBeNull();
  });

  it("says why an import is refused", async () => {
    await shown();
    api.post.mockRejectedValueOnce(refusal(422, { reason: "several" }));
    await choose("folder");
    expect((await screen.findByRole("alert")).textContent).toContain("several skills");
    api.post.mockRejectedValueOnce(refusal(422, { reason: "from_a_later_version" }));
    await choose("folder");
    await waitFor(() =>
      expect(screen.getByRole("alert").textContent).toBe("The skill could not be imported.")
    );
  });

  it("deletes one after a confirmation, by its name whatever it holds", async () => {
    items = [skill("été")];
    await shown();
    api.delete.mockResolvedValue(null);
    fireEvent.click(within(row("été")).getByTestId("skill-delete"));
    items = [];
    fireEvent.click(await screen.findByTestId("skill-delete-dialog-confirm"));
    await waitFor(() =>
      expect(api.delete).toHaveBeenCalledWith(`/skills/${encodeURIComponent("été")}`)
    );
    await waitFor(() => expect(screen.queryAllByTestId("skill-row")).toHaveLength(0));
  });

  it("says why a deletion is refused, and nothing for one already gone", async () => {
    await shown();
    const remove = async () => {
      fireEvent.click(within(row("report")).getByTestId("skill-delete"));
      fireEvent.click(await screen.findByTestId("skill-delete-dialog-confirm"));
    };
    api.delete.mockRejectedValueOnce(refusal(409, { reason: "no_trash" }));
    await remove();
    expect((await screen.findByRole("alert")).textContent).toBe(en.refused.no_trash);
    api.delete.mockRejectedValueOnce(refusal(500));
    await remove();
    await waitFor(() => expect(screen.getByRole("alert").textContent).toBe(en.errors.delete));
    api.delete.mockRejectedValueOnce(refusal(404));
    await remove();
    await waitFor(() => expect(screen.queryByRole("alert")).toBeNull());
  });

  it("opens the folder, says when it could not, and reads the list again on focus", async () => {
    await shown();
    window.skillsAPI.openFolder.mockResolvedValue(false);
    fireEvent.click(screen.getByTestId("skills-open-folder"));
    expect((await screen.findByRole("alert")).textContent).toContain("folder");
    items = [...items, skill("dropped-in", { origin: "added" })];
    fireEvent(window, new Event("focus"));
    await waitFor(() => expect(row("dropped-in").textContent).toContain("Added to the folder"));
  });
});
