import { describe, it, expect } from "vitest";
import { answerExcerpt, EXCERPT_MAX_CHARS } from "./answerExcerpt";

// The beginning of an answer as a system notification quotes it: plain text,
// one line, cut short.

describe("answerExcerpt", () => {
  it("keeps a short plain answer as it is", () => {
    expect(answerExcerpt("Paris is the capital of France.")).toBe(
      "Paris is the capital of France."
    );
  });

  it("strips the markdown and joins the lines", () => {
    const answer = [
      "## Summary",
      "",
      "Here is **the plan**, with _one_ `step` and a [link](https://example.com):",
      "- first item",
      "> a quote",
      "![a chart](data:image/png;base64,xyz)",
    ].join("\n");
    expect(answerExcerpt(answer)).toBe(
      "Summary Here is the plan, with one step and a link: first item a quote a chart"
    );
  });

  it("quotes the code of a code block, without its fences", () => {
    expect(answerExcerpt("Run this:\n```bash\nnpm test\n```\nDone.")).toBe(
      "Run this: npm test Done."
    );
  });

  it("drops reasoning that reached the answer text, and HTML tags", () => {
    expect(answerExcerpt("<think>Let me see.</think>The answer is <b>42</b>.")).toBe(
      "The answer is 42."
    );
  });

  it("cuts a long answer at a word, with an ellipsis", () => {
    const excerpt = answerExcerpt(`${"word ".repeat(60)}end`);
    expect(excerpt.length).toBeLessThanOrEqual(EXCERPT_MAX_CHARS);
    expect(excerpt.endsWith("word…")).toBe(true);
  });

  it("cuts a long word-less answer anyway", () => {
    const excerpt = answerExcerpt("x".repeat(500));
    expect(excerpt).toBe(`${"x".repeat(EXCERPT_MAX_CHARS - 1)}…`);
  });

  it.each([[""], ["   \n "], [null], [undefined], ["```\n```"]])(
    "answers an empty string for nothing to quote (%j)",
    (content) => {
      expect(answerExcerpt(content)).toBe("");
    }
  );
});
