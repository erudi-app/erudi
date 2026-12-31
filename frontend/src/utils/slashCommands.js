/**
 * The slash commands of the chat composer (#585).
 *
 * A command's `name` is a fixed English identifier, typed as `/<name>` in
 * every interface language and never translated; its one-line description is
 * `chat:commands.<name>.description`. `args` lists the only words a command
 * accepts after its name (none, or `global` for `/config`), `scopes` the pages
 * that offer it: a conversation, the new-conversation page where the commands
 * edit the draft it is created from, or the Arena, where they run for every
 * panel; and `argScopes` the pages that take its arguments, when not all do.
 *
 * The grammar is exact: a message runs a command only when it is `/<name>` or
 * `/<name> <arg>` with an accepted argument (surrounding whitespace aside).
 * Anything else is an ordinary message for the model: an unknown name, an
 * argument the command does not take, or text before the command. On the
 * new-conversation page `/compact`, `/context`, `/export`, `/mcp`, `/memory` and `/permissions`
 * (which need a conversation) are not offered; typed exactly there, they send
 * nothing either.
 *
 * The registry order is the composer's drop-up (/config, /context, /compact,
 * /effort, /export, /mcp, /memory, /model, /permissions). The composer's "+" menu offers, after adding
 * files, the commands of `PLUS_MENU_COMMANDS` the page offers, in that order.
 */
import { skillDescription } from "./skills";

export const COMMAND_SCOPES = Object.freeze({
  CONVERSATION: "conversation",
  DRAFT: "draft",
  ARENA: "arena",
});

const BOTH = [COMMAND_SCOPES.CONVERSATION, COMMAND_SCOPES.DRAFT];
const CONVERSATION_ONLY = [COMMAND_SCOPES.CONVERSATION];
const CONVERSATION_AND_ARENA = [COMMAND_SCOPES.CONVERSATION, COMMAND_SCOPES.ARENA];
const EVERYWHERE = [...BOTH, COMMAND_SCOPES.ARENA];

export const SLASH_COMMANDS = Object.freeze([
  Object.freeze({ name: "config", args: ["global"], argScopes: BOTH, scopes: EVERYWHERE }),
  Object.freeze({ name: "context", args: [], scopes: CONVERSATION_AND_ARENA }),
  Object.freeze({ name: "compact", args: [], scopes: CONVERSATION_AND_ARENA }),
  Object.freeze({ name: "effort", args: [], scopes: EVERYWHERE }),
  Object.freeze({ name: "export", args: [], scopes: CONVERSATION_ONLY }),
  Object.freeze({ name: "mcp", args: [], scopes: CONVERSATION_AND_ARENA }),
  Object.freeze({ name: "memory", args: [], scopes: CONVERSATION_ONLY }),
  Object.freeze({ name: "model", args: [], scopes: EVERYWHERE }),
  Object.freeze({ name: "permissions", args: [], scopes: CONVERSATION_AND_ARENA }),
]);

/** The commands the composer's "+" menu offers, in its order. */
export const PLUS_MENU_COMMANDS = Object.freeze(["compact", "context", "export"]);

// Whether a page takes the words a command accepts after its name.
const takesArgs = (command, scope) => (command.argScopes ?? command.scopes).includes(scope);

/** The commands a page offers, in registry order, with the arguments it takes. */
export function commandsFor(scope, registry = SLASH_COMMANDS) {
  return registry
    .filter((command) => command.scopes.includes(scope))
    .map((command) => (takesArgs(command, scope) ? command : { ...command, args: [] }));
}

/**
 * The commands a page does not offer, in registry order, a command whose
 * arguments it does not take included: read after the ones it offers
 * (`parseSlashCommand`), it then matches with its argument alone.
 */
export function commandsOutside(scope, registry = SLASH_COMMANDS) {
  return registry.filter((command) => !takesArgs(command, scope));
}

// While a conversation's turn is live — from the send to the end of the
// stream — switching model waits for it to end (the header would name a model
// other than the one answering), and so do /context (a snapshot taken
// mid-turn would outlive the turn as if current) and /compact (the history it
// rewrites is being written). Applied to the model pickers (the header's and
// the settings window's) and in the composer.
const WAIT_FOR_ANSWER = ["model", "context", "compact"];

/** Whether `command` does nothing while its conversation answers. */
export function waitsForAnswer(command) {
  return WAIT_FOR_ANSWER.includes(command.name);
}

/** The commands of the "+" menu among `commands`, in the menu's order. */
export function plusMenuCommands(commands) {
  return PLUS_MENU_COMMANDS.map((name) => commands.find((c) => c.name === name)).filter(Boolean);
}

/**
 * The command `text` runs among `commands`, as `{ name, arg }` (`arg` null
 * when none was given), or null when `text` is an ordinary message.
 */
export function parseSlashCommand(text, commands) {
  const tokens = (text || "").trim().split(/\s+/);
  if (tokens.length > 2 || !tokens[0].startsWith("/")) {
    return null;
  }
  const command = commands.find((c) => `/${c.name}` === tokens[0]);
  if (!command) {
    return null;
  }
  if (tokens.length === 1) {
    return { name: command.name, arg: null };
  }
  return command.args.includes(tokens[1]) ? { name: command.name, arg: tokens[1] } : null;
}

/**
 * The skills that can be named in a message, from `GET /skills/`, as the
 * drop-up lists them: the ones in use. A message that starts with `/<name>` goes
 * to the model as it is typed; the backend puts the skill before it. No skill
 * has the name of a command (backend/src/skills/names.py).
 */
export function skillCommands(skills) {
  return (Array.isArray(skills) ? skills : [])
    .filter((skill) => skill.enabled && !skill.problem)
    .map((skill) => ({ name: skill.name, description: skillDescription(skill), skill: true }));
}

/**
 * The commands the drop-up lists while the composer holds `text`: those whose
 * `/<name>` starts with it, as long as `text` is a slash followed by no
 * whitespace (a space after a complete name closes the list).
 */
export function matchCommands(text, commands) {
  if (!/^\/\S*$/.test(text || "")) {
    return [];
  }
  return commands.filter((command) => `/${command.name}`.startsWith(text));
}
