import { afterEach, describe, it, expect } from "vitest";
import i18n from "../i18n";
import {
  callSummary,
  callText,
  decisionLine,
  explanationText,
  exportedApprovalLine,
  groupLabel,
  groupRules,
  isWaitingForApproval,
  requestSummary,
  ruleWords,
  withoutApprovalMarker,
  toolHint,
  toolLabel,
} from "./permissions";

const search = {
  tool_call_id: "c1",
  tool: "web_search",
  tool_key: "web_search",
  args: { query: "llama.cpp releases", max_results: 5 },
  explanation: { key: "web_search", params: { query: "llama.cpp releases" } },
};

afterEach(async () => {
  await i18n.changeLanguage("en");
});

describe("tool permissions copy", () => {
  it("names a known tool and falls back to the key for one the catalog lacks", () => {
    expect(toolLabel("web_search")).toBe("Web search");
    expect(toolHint("calculator")).toBe("do a calculation");
    expect(toolLabel("github.create_issue")).toBe("github.create_issue");
    expect(toolHint("github.create_issue")).toBeNull();
    expect(groupLabel("search")).toBe("Search and memory");
    expect(groupLabel("files")).toBe("Files (shell)");
    expect(groupLabel("brand_new")).toBe("brand_new");
  });

  it("builds the explanation from its template, in the interface language", async () => {
    expect(explanationText(search)).toBe(
      "Searches the web for “llama.cpp releases”: the query leaves this computer."
    );
    // The full catalog key is accepted too.
    expect(
      explanationText({
        ...search,
        explanation: { key: "permissions:explain.calculator", params: { expression: "2+2" } },
      })
    ).toBe("Calculates 2+2.");
    await i18n.changeLanguage("fr");
    expect(explanationText(search)).toBe(
      "Recherche « llama.cpp releases » sur le web : la requête quitte cet ordinateur."
    );
  });

  it("says the generic sentence for a key without a template, or no explanation", () => {
    const call = { tool: "mcp_tool", explanation: { key: "unknown_one", params: {} } };
    expect(explanationText(call)).toBe("Uses the tool “mcp_tool” with the arguments above.");
    expect(explanationText({ tool: "x" })).toBe("Uses the tool “x” with the arguments above.");
  });

  it("writes the whole call, every argument, nothing cut", () => {
    const long = "a".repeat(500);
    expect(callText({ tool: "web_search", args: { query: long, filters: { site: "x" } } })).toBe(
      `web_search\nquery: ${long}\nfilters: {"site":"x"}`
    );
    expect(callText({ tool: "noop", args: {} })).toBe("noop");
  });

  it("summarizes a call with its display name and first argument", () => {
    expect(callSummary(search)).toBe("Web search · llama.cpp releases");
    expect(callSummary({ tool: "x", args: {} })).toBe("x");
    expect(requestSummary([search, search])).toBe("Web search · llama.cpp releases (+1)");
    expect(requestSummary([])).toBe("");
  });

  it("names an MCP tool by its server and its own name, never by its key", () => {
    const origin = { server: "GitHub", tool: "create_issue" };
    expect(ruleWords({ tool_key: "mcp:4/create_issue", origin })).toEqual({
      label: "create_issue",
      hint: "GitHub",
    });
    expect(ruleWords({ tool_key: "calculator" }).label).toBe("Calculator");
    const call = {
      tool: "github_create_issue",
      tool_key: "mcp:4/create_issue",
      args: { title: "Bug" },
      explanation: { key: "mcp", params: origin },
    };
    expect(callSummary(call)).toBe("github_create_issue · Bug");
    expect(explanationText(call)).toBe(
      "Uses the “create_issue” tool of the GitHub server, with the arguments above."
    );
  });

  it("recognises the stored line of a paused answer", () => {
    expect(isWaitingForApproval("[Waiting for the user's approval.]")).toBe(true);
    expect(isWaitingForApproval("An answer.")).toBe(false);
    expect(isWaitingForApproval(null)).toBe(false);
  });

  it("recognises the paused line after the notices that open the answer", () => {
    const stored = "*This model doesn't support images.*\n\n[Waiting for the user's approval.]";
    expect(isWaitingForApproval(stored)).toBe(true);
    expect(withoutApprovalMarker(stored)).toBe("*This model doesn't support images.*");
    expect(withoutApprovalMarker("[Waiting for the user's approval.]")).toBe("");
    expect(withoutApprovalMarker("An answer.")).toBe("An answer.");
  });

  it("words every folded line", () => {
    const decided = (decision, by, scope = null) => ({ decision, by, scope });
    expect(decisionLine(decided("allowed", "user", "once"))).toEqual({
      tone: "allowed",
      label: "Allowed by you",
    });
    expect(decisionLine(decided("allowed", "user", "conversation")).label).toBe(
      "Allowed for this conversation"
    );
    expect(decisionLine(decided("allowed", "user", "always")).label).toBe("Always allowed");
    expect(decisionLine(decided("refused", "user"))).toEqual({
      tone: "refused",
      label: "Refused by you",
    });
    expect(decisionLine(decided("refused", "stop")).label).toBe("Refused: you stopped the answer");
    expect(decisionLine(decided("refused", "model_change")).label).toBe(
      "Refused: the model changed"
    );
    expect(decisionLine(decided("refused", "mode_change")).label).toBe(
      "Refused: the permission mode changed"
    );
    expect(decisionLine(decided("refused", "compaction")).label).toBe(
      "Refused: the conversation was compacted"
    );
    expect(decisionLine(decided("refused", "new_message")).label).toBe(
      "Refused: a new message was sent"
    );
    expect(decisionLine(decided("interrupted", "quit"))).toEqual({
      tone: "interrupted",
      label: "Request interrupted",
    });
    expect(decisionLine(null).tone).toBe("interrupted");
  });

  it("writes one export line per request", () => {
    const request = { calls: [search] };
    expect(exportedApprovalLine(request, null)).toBe(
      "Permission asked: Web search · llama.cpp releases"
    );
    expect(
      exportedApprovalLine(request, {
        decision: "refused",
        by: "user",
        scope: null,
        reason: "not now",
      })
    ).toBe("Refused by you · Web search · llama.cpp releases Your reason: “not now”");
  });

  it("groups the rules in the order they come", () => {
    const rules = [
      { tool_key: "web_search", group: "search", decision: "ask" },
      { tool_key: "calculator", group: "other", decision: "allow" },
      { tool_key: "knowledge_base", group: "search", decision: "allow" },
    ];
    expect(groupRules(rules)).toEqual([
      { group: "search", rules: [rules[0], rules[2]] },
      { group: "other", rules: [rules[1]] },
    ]);
  });
});
