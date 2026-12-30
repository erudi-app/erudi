import { describe, it, expect } from "vitest";
import { highlightParts } from "./highlight";

describe("highlightParts", () => {
  it("marks every occurrence, whatever its case, keeping the text's own case", () => {
    expect(highlightParts("La Garantie et la garantie", "garantie")).toEqual([
      { text: "La ", match: false },
      { text: "Garantie", match: true },
      { text: " et la ", match: false },
      { text: "garantie", match: true },
    ]);
  });

  it("takes the query's special characters literally", () => {
    expect(highlightParts("100% (sure)", "% (s")).toEqual([
      { text: "100", match: false },
      { text: "% (s", match: true },
      { text: "ure)", match: false },
    ]);
  });

  it("collapses the whitespace inside the query, as the excerpt does", () => {
    expect(highlightParts("a b c", "  b   c ")).toEqual([
      { text: "a ", match: false },
      { text: "b c", match: true },
    ]);
  });

  it("marks nothing for a blank query, and returns nothing for an empty text", () => {
    expect(highlightParts("text", "  ")).toEqual([{ text: "text", match: false }]);
    expect(highlightParts("", "x")).toEqual([]);
    expect(highlightParts(null, "x")).toEqual([]);
  });
});
