import i18n from "../i18n";

// The agent's tool permissions, as the interface shows them: the three modes,
// the three rule decisions, the four answers a card takes, and the copy built
// from what the backend sends (tool keys, groups, explanations). The backend
// sends codes, never sentences; every label here is looked up at call time
// (docs/i18n.md rule 4). A tool key, a group or an explanation the catalog has
// no entry for still shows: the key itself, or the generic sentence.

/** The permission modes, in the order every control offers them. */
export const PERMISSION_MODES = Object.freeze(["ask", "auto", "never_ask"]);

/** The decisions a rule takes, in the order every control offers them. */
export const RULE_DECISIONS = Object.freeze(["allow", "ask", "refuse"]);

/**
 * The keys no rule can allow and no mode answers for: each call asks, and its
 * card is allowed once (`always_asks`, backend/src/agents/permissions.py).
 */
export const ALWAYS_ASKED = Object.freeze(["skill.install"]);

/** The decisions the rule of `toolKey` may take. */
export function decisionsFor(toolKey) {
  return ALWAYS_ASKED.includes(toolKey)
    ? RULE_DECISIONS.filter((decision) => decision !== "allow")
    : RULE_DECISIONS;
}

/** The rule keys a call asks under. */
export const askedKeys = (call) => call?.explanation?.tool_keys ?? [call?.tool_key ?? call?.tool];

/** The answers a card takes (`POST .../approvals/{approval_id}`). */
export const APPROVAL_ANSWERS = Object.freeze({
  ALLOW_ONCE: "allow_once",
  ALLOW_CONVERSATION: "allow_conversation",
  ALLOW_ALWAYS: "allow_always",
  REFUSE: "refuse",
});

// The stored content of an answer paused on a card (backend contract): never
// shown, the card stands in its place.
const WAITING_FOR_APPROVAL_MARKER = "[Waiting for the user's approval.]";

/**
 * Whether a stored answer is paused on a card: it ends with the pending line,
 * alone or after the notices that open the answer (a paragraph of its own).
 */
export function isWaitingForApproval(content) {
  return String(content ?? "")
    .trimEnd()
    .endsWith(WAITING_FOR_APPROVAL_MARKER);
}

/** A stored answer without its pending line: what is left to show (its notices). */
export function withoutApprovalMarker(content) {
  const text = String(content ?? "");
  if (!isWaitingForApproval(text)) return text;
  const trimmed = text.trimEnd();
  return trimmed.slice(0, trimmed.length - WAITING_FOR_APPROVAL_MARKER.length).trimEnd();
}

// The 409 an answer gets when its card was already answered (a second click,
// another window): the conversation is read again, nothing is said.
export const APPROVAL_NOT_PENDING = "approval_not_pending";

const lookup = (key, values) => (i18n.exists(key) ? i18n.t(key, values) : null);

/** A tool's name for the user: the catalog's, else its key. */
export function toolLabel(toolKey) {
  return lookup(`permissions:tools.${toolKey}.label`) ?? String(toolKey ?? "");
}

/** What a tool does, in a few words, or null when the catalog has nothing. */
export function toolHint(toolKey) {
  return lookup(`permissions:tools.${toolKey}.hint`);
}

/** A rule's name and hint: an MCP tool's are its own and its server's. */
export function ruleWords({ tool_key: toolKey, origin }) {
  if (origin) return { label: origin.tool, hint: origin.server };
  return { label: toolLabel(toolKey), hint: toolHint(toolKey) };
}

/** What a call asks to do, for the card's title: its rules' names, or an MCP
 * tool's own and its server's, whose key is made of ids. */
export function askedLabels(call) {
  const { key, params } = call?.explanation ?? {};
  if (key === "mcp") return [`${params.server} · ${params.tool}`];
  return askedKeys(call).map(toolLabel);
}

/** A group of rules' heading: the catalog's, else the group's code. */
export function groupLabel(group) {
  return lookup(`permissions:groups.${group}`) ?? String(group ?? "");
}

const EXPLAIN_PREFIX = "permissions:explain.";

/**
 * The sentence that explains a call, from its `explanation: {key, params}`.
 * `key` is the template's name (`web_search`), or the full catalog key
 * (`permissions:explain.web_search`); a key without a template, or no
 * explanation at all, gives the generic sentence naming the tool.
 */
export function explanationText(call) {
  const shell = shellSentences(call);
  if (shell) return shell.join(" ");
  const { key, params } = call?.explanation ?? {};
  const name = typeof key === "string" ? key.replace(EXPLAIN_PREFIX, "") : "";
  const values = { tool: call?.tool ?? "", ...(params ?? {}) };
  const full = `${EXPLAIN_PREFIX}${name}`;
  if (name && name !== "generic" && i18n.exists(full)) {
    return i18n.t(full, values);
  }
  return i18n.t(`${EXPLAIN_PREFIX}generic`, values);
}

const SHELL_PREFIX = "permissions:explain.shell.";

/**
 * A shell command's sentences (`explanation.key` "shell"), each from its
 * template (`permissions:explain.shell.<key>`) with the place it happens in
 * (`where.<place>`; `params.folder` names the folder the user chose), or null for any other call. The backend builds them from
 * the command's measured effects (backend/src/shell/effects.py); a sentence
 * whose template the catalog lacks is left out, and a command left with none
 * says it changes files.
 */
export function shellSentences(call) {
  const explanation = call?.explanation;
  if (explanation?.key !== "shell" || !Array.isArray(explanation.sentences)) return null;
  const place = explanation.params?.where;
  const where =
    lookup(`${SHELL_PREFIX}where.${place}`, { folder: explanation.params?.folder }) ?? "";
  const sentences = explanation.sentences
    .filter(
      (s) => s && typeof s.key === "string" && i18n.exists(`${SHELL_PREFIX}${s.key}`, s.params)
    )
    .map((s) => i18n.t(`${SHELL_PREFIX}${s.key}`, { ...(s.params ?? {}), where }));
  return sentences.length > 0 ? sentences : [i18n.t(`${SHELL_PREFIX}changes`, { where })];
}

/** One argument's value as text: strings as they are, anything else as JSON. */
function argumentText(value) {
  if (typeof value === "string") return value;
  if (value === undefined) return "";
  return JSON.stringify(value);
}

/**
 * The exact call, whole: the tool's name, then one `name: value` line per
 * argument. Nothing is cut: the card shows it as it will run.
 */
export function callText(call) {
  const args = call?.args && typeof call.args === "object" ? call.args : {};
  // A command is shown as it runs, alone.
  if (call?.kind === "command" && typeof args.command === "string") return args.command;
  const lines = [String(call?.tool ?? "")];
  for (const [name, value] of Object.entries(args)) {
    lines.push(`${name}: ${argumentText(value)}`);
  }
  return lines.join("\n");
}

/** The tool's name for the user and its first argument's value, on one line. */
export function callSummary(call) {
  // An MCP tool's key is made of ids: the name the model calls it by says more.
  const named = call?.tool_key && !String(call.tool_key).startsWith("mcp:");
  const name = named ? toolLabel(call.tool_key) : String(call?.tool ?? "");
  const args = call?.args && typeof call.args === "object" ? Object.values(call.args) : [];
  const first = args.length > 0 ? argumentText(args[0]).replace(/\s+/g, " ").trim() : "";
  return first ? `${name} · ${first}` : name;
}

/** The summary of a request's calls: the first call's, and how many follow. */
export function requestSummary(calls) {
  const list = Array.isArray(calls) ? calls : [];
  if (list.length === 0) return "";
  const head = callSummary(list[0]);
  return list.length > 1 ? `${head} (+${list.length - 1})` : head;
}

// The folded line of a refusal the user's gesture caused, by `by`.
const REFUSED_BY_KEYS = {
  stop: "permissions:line.refusedStop",
  model_change: "permissions:line.refusedModelChange",
  mode_change: "permissions:line.refusedModeChange",
  compaction: "permissions:line.refusedCompaction",
  new_message: "permissions:line.refusedNewMessage",
};

/**
 * What a decided (or interrupted) request's folded line says: `{tone, label}`,
 * `tone` "allowed", "refused" or "interrupted". A request with no decision
 * that is no longer waiting reads as interrupted.
 */
export function decisionLine(decision) {
  if (!decision || decision.decision === "interrupted") {
    return { tone: "interrupted", label: i18n.t("permissions:line.interrupted") };
  }
  if (decision.decision === "allowed") {
    const key =
      decision.scope === "conversation"
        ? "permissions:line.allowedConversation"
        : decision.scope === "always"
          ? "permissions:line.allowedAlways"
          : "permissions:line.allowedByYou";
    return { tone: "allowed", label: i18n.t(key) };
  }
  const key = REFUSED_BY_KEYS[decision.by] ?? "permissions:line.refusedByYou";
  return { tone: "refused", label: i18n.t(key) };
}

/** The Markdown export's line for one request (utils/conversationExport.js). */
export function exportedApprovalLine(request, decision) {
  const summary = requestSummary(request?.calls);
  if (!decision) {
    return i18n.t("permissions:export.requested", { call: summary });
  }
  const { label } = decisionLine(decision);
  const reason =
    decision.decision === "refused" && decision.reason
      ? ` ${i18n.t("permissions:line.reason", { reason: decision.reason })}`
      : "";
  return `${label} · ${summary}${reason}`;
}

/** The rules of a list, grouped by `group` in the order they come. */
export function groupRules(rules) {
  const groups = [];
  const byGroup = new Map();
  for (const rule of Array.isArray(rules) ? rules : []) {
    const group = rule.group ?? "other";
    if (!byGroup.has(group)) {
      const entry = { group, rules: [] };
      byGroup.set(group, entry);
      groups.push(entry);
    }
    byGroup.get(group).rules.push(rule);
  }
  return groups;
}
