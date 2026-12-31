// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor } from "@testing-library/react";
import "../i18n";

// The skills in the composer's drop-up (#542): after the page's commands, by
// their names; one that is picked is written in the message, which goes to the
// model as it is typed.
const api = vi.hoisted(() => ({ get: vi.fn() }));
vi.mock("../services/api/client", () => ({ default: api }));

import QuestionInput from "./QuestionInput.jsx";
import { COMMAND_SCOPES, commandsFor } from "../utils/slashCommands";

const skill = (name, more = {}) => ({
  name,
  description: `Does ${name}`,
  enabled: true,
  problem: null,
  ...more,
});
const textarea = () => screen.getByTestId("composer-input");
const type = (value) => fireEvent.change(textarea(), { target: { value } });
const enter = () => fireEvent.keyDown(textarea(), { key: "Enter" });
const names = () => screen.queryAllByRole("option").map((o) => o.dataset.command);

let onSend;
let onCommand;

beforeEach(() => {
  onSend = vi.fn();
  onCommand = vi.fn();
  api.get.mockReset();
  api.get.mockResolvedValue({
    items: [
      skill("skill-creator"),
      skill("monthly-report"),
      skill("off", { enabled: false }),
      skill("broken", { problem: "no_skill_md" }),
    ],
  });
  render(
    <QuestionInput
      onSend={onSend}
      onCommand={onCommand}
      commands={commandsFor(COMMAND_SCOPES.CONVERSATION)}
    />
  );
});
afterEach(cleanup);

describe("the skills in the composer", () => {
  it("reads them at the slash alone, and lists the ones in use after the commands", async () => {
    type("hello");
    expect(api.get).not.toHaveBeenCalled();
    type("/");
    await waitFor(() => expect(names()).toContain("monthly-report"));
    expect(api.get).toHaveBeenCalledTimes(1);
    expect(api.get).toHaveBeenCalledWith("/skills/");
    expect(names().slice(-3)).toEqual(["permissions", "skill-creator", "monthly-report"]);
    expect(screen.getByText("Does monthly-report")).toBeTruthy();
    expect(screen.getByText("Skills")).toBeTruthy();
    type("/m");
    expect(names()).toEqual(["mcp", "memory", "model", "monthly-report"]);
    expect(api.get).toHaveBeenCalledTimes(1);
  });

  it("writes the picked one, then sends the message as typed", async () => {
    type("/mon");
    await waitFor(() => expect(names()).toEqual(["monthly-report"]));
    enter();
    expect(textarea().value).toBe("/monthly-report ");
    expect(onSend).not.toHaveBeenCalled();
    expect(names()).toEqual([]);
    type("/monthly-report for May");
    enter();
    expect(onSend.mock.calls[0][0]).toBe("/monthly-report for May");
    expect(onCommand).not.toHaveBeenCalled();
  });

  it("takes a click and Tab the same way, and a whole name sends at once", async () => {
    type("/sk");
    await waitFor(() => expect(names()).toEqual(["skill-creator"]));
    fireEvent.click(screen.getByRole("option"));
    expect(textarea().value).toBe("/skill-creator ");
    type("/sk");
    await waitFor(() => expect(names()).toEqual(["skill-creator"]));
    fireEvent.keyDown(textarea(), { key: "Tab" });
    expect(textarea().value).toBe("/skill-creator ");
    type("/skill-creator");
    enter();
    expect(onSend.mock.calls[0][0]).toBe("/skill-creator");
  });

  it("still runs a command, and lists the commands when the skills cannot be read", async () => {
    api.get.mockRejectedValue(new Error("down"));
    type("/comp");
    expect(names()).toEqual(["compact"]);
    enter();
    expect(onCommand).toHaveBeenCalledWith({ name: "compact", arg: null });
  });
});
