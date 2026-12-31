import fs from "node:fs";
import { fileURLToPath } from "node:url";
import arena from "../locales/en/arena.json";
import { describe, it, expect } from "vitest";
import {
  COMMAND_SCOPES,
  SLASH_COMMANDS,
  commandsFor,
  commandsOutside,
  waitsForAnswer,
  matchCommands,
  parseSlashCommand,
  plusMenuCommands,
} from "./slashCommands";

// The slash-command registry (#585): fixed English identifiers, an exact
// grammar per command, and the page each command is offered on.

const ALL = commandsFor(COMMAND_SCOPES.CONVERSATION);

describe("the registry", () => {
  it("has a reason to give for every command the Arena leaves out", () => {
    for (const { name } of commandsOutside(COMMAND_SCOPES.ARENA)) {
      expect(typeof arena.commands[name]?.unavailable, name).toBe("string");
    }
  });

  it("offers the nine commands in a conversation, and three on the new-conversation page", () => {
    expect(SLASH_COMMANDS.map((c) => c.name)).toEqual([
      "config",
      "context",
      "compact",
      "effort",
      "export",
      "mcp",
      "memory",
      "model",
      "permissions",
    ]);
    expect(commandsFor(COMMAND_SCOPES.CONVERSATION).map((c) => c.name)).toEqual([
      "config",
      "context",
      "compact",
      "effort",
      "export",
      "mcp",
      "memory",
      "model",
      "permissions",
    ]);
    expect(commandsFor(COMMAND_SCOPES.DRAFT).map((c) => c.name)).toEqual([
      "config",
      "effort",
      "model",
    ]);
  });

  it("keeps two explicit orders: the drop-up's (the registry's) and the + menu's", () => {
    expect(matchCommands("/", ALL).map((c) => c.name)).toEqual([
      "config",
      "context",
      "compact",
      "effort",
      "export",
      "mcp",
      "memory",
      "model",
      "permissions",
    ]);
    expect(plusMenuCommands(ALL).map((c) => c.name)).toEqual(["compact", "context", "export"]);
    // Only the commands the page offers.
    expect(plusMenuCommands(commandsFor(COMMAND_SCOPES.DRAFT))).toEqual([]);
    expect(plusMenuCommands(ALL.filter((c) => c.name !== "context")).map((c) => c.name)).toEqual([
      "compact",
      "export",
    ]);
  });

  it("takes /export with no argument", () => {
    expect(parseSlashCommand("/export", ALL)).toEqual({ name: "export", arg: null });
    expect(parseSlashCommand("/export now", ALL)).toBeNull();
  });

  it("names the commands a page does not offer: /compact, /context, /export, /mcp, /memory and /permissions before a conversation exists", () => {
    expect(commandsOutside(COMMAND_SCOPES.DRAFT).map((c) => c.name)).toEqual([
      "context",
      "compact",
      "export",
      "mcp",
      "memory",
      "permissions",
    ]);
    expect(commandsOutside(COMMAND_SCOPES.CONVERSATION)).toEqual([]);
  });

  it("leaves the export, the memory and the defaults of a model out of the Arena", () => {
    const offered = commandsFor(COMMAND_SCOPES.ARENA);
    const outside = commandsOutside(COMMAND_SCOPES.ARENA);
    expect(offered.map((c) => c.name)).toEqual([
      "config",
      "context",
      "compact",
      "effort",
      "mcp",
      "model",
      "permissions",
    ]);
    expect(outside.map((c) => c.name)).toEqual(["config", "export", "memory"]);
    expect(parseSlashCommand("/config", offered)).toEqual({ name: "config", arg: null });
    expect(parseSlashCommand("/config global", offered)).toBeNull();
    expect(parseSlashCommand("/config global", outside)).toEqual({ name: "config", arg: "global" });
  });

  it("names the commands that wait for the answer being written", () => {
    expect(ALL.filter(waitsForAnswer).map((c) => c.name)).toEqual(["context", "compact", "model"]);
  });
});

describe("parseSlashCommand: exact match only", () => {
  it.each([
    ["/config", { name: "config", arg: null }],
    ["/config global", { name: "config", arg: "global" }],
    ["  /model  ", { name: "model", arg: null }],
  ])("%j runs a command", (text, expected) => {
    expect(parseSlashCommand(text, ALL)).toEqual(expected);
  });

  it.each([
    ["please /config this"],
    ["/foo"],
    ["/config everything"],
    ["/config global now"],
    ["/effort high"],
    ["/Config"],
    ["config"],
    ["/conf"],
  ])("%j is a normal message", (text) => {
    expect(parseSlashCommand(text, ALL)).toBeNull();
  });

  it("does not run a command the page does not offer", () => {
    const onlyEffort = ALL.filter((c) => c.name === "effort");
    expect(parseSlashCommand("/config", onlyEffort)).toBeNull();
  });
});

describe("matchCommands: the drop-up list", () => {
  it("narrows by prefix", () => {
    expect(matchCommands("/con", ALL).map((c) => c.name)).toEqual(["config", "context"]);
    expect(matchCommands("/com", ALL).map((c) => c.name)).toEqual(["compact"]);
    expect(matchCommands("/m", ALL).map((c) => c.name)).toEqual(["mcp", "memory", "model"]);
    expect(matchCommands("/p", ALL).map((c) => c.name)).toEqual(["permissions"]);
    expect(matchCommands("/e", ALL).map((c) => c.name)).toEqual(["effort", "export"]);
  });

  it("keeps a complete name listed until a space follows it", () => {
    expect(matchCommands("/config", ALL).map((c) => c.name)).toEqual(["config"]);
    expect(matchCommands("/config ", ALL)).toEqual([]);
    expect(matchCommands("/config global", ALL)).toEqual([]);
  });

  it("lists nothing for text that is not a command prefix", () => {
    expect(matchCommands("", ALL)).toEqual([]);
    expect(matchCommands("hello /config", ALL)).toEqual([]);
    expect(matchCommands("/zzz", ALL)).toEqual([]);
    expect(matchCommands(" /config", ALL)).toEqual([]);
  });
});

describe("the commands and the skills", () => {
  it("shares the names no skill may take with the backend", () => {
    const table = JSON.parse(
      fs.readFileSync(
        fileURLToPath(
          new URL("../../../backend/tests/fixtures/slash_commands.json", import.meta.url)
        ),
        "utf8"
      )
    );
    expect([...SLASH_COMMANDS.map((c) => c.name)].sort()).toEqual(table.built_in);
  });
});
