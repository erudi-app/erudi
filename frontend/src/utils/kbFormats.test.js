import { describe, it, expect } from "vitest";
import { isSupportedKbFile } from "./kbFormats";

describe("isSupportedKbFile", () => {
  it("accepts every document format the ingestion pipeline extracts", () => {
    ["report.pdf", "notes.txt", "contract.docx", "data.xlsx", "table.csv", "readme.md"].forEach(
      (f) => expect(isSupportedKbFile(f)).toBe(true)
    );
  });

  it("is case-insensitive", () => {
    expect(isSupportedKbFile("REPORT.PDF")).toBe(true);
    expect(isSupportedKbFile("Notes.Md")).toBe(true);
  });

  it("rejects unsupported or extensionless files", () => {
    ["photo.png", "archive.zip", "binary.exe", "noext"].forEach((f) =>
      expect(isSupportedKbFile(f)).toBe(false)
    );
  });
});
