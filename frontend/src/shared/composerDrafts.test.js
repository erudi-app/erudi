import { describe, it, expect, beforeEach } from "vitest";
import {
  dropDraft,
  getDraft,
  MAX_DRAFTS,
  mergeRestoredText,
  resetComposerDrafts,
  setDraft,
} from "./composerDrafts";

beforeEach(resetComposerDrafts);

const empty = { text: "", images: [], imagePaths: [], attachments: [] };

describe("composerDrafts", () => {
  it("keeps the drafts of two keys apart, attachments and images included", () => {
    setDraft(1, {
      text: "in A",
      images: ["data:image/png;base64,AA"],
      imagePaths: ["/a.png"],
      attachments: [{ name: "a.pdf", path: "/a.pdf" }],
    });
    setDraft("2", { ...empty, text: "in B" });

    expect(getDraft("1")).toEqual({
      text: "in A",
      images: ["data:image/png;base64,AA"],
      imagePaths: ["/a.png"],
      attachments: [{ name: "a.pdf", path: "/a.pdf" }],
    });
    expect(getDraft(2)).toEqual({ ...empty, text: "in B" });
    expect(getDraft("3")).toEqual(empty);
  });

  it("returns copies, so a caller cannot change a saved draft", () => {
    setDraft("a", { ...empty, text: "x", attachments: [{ name: "n", path: "p" }] });
    const draft = getDraft("a");
    draft.attachments[0].name = "changed";
    draft.images.push("z");
    expect(getDraft("a").attachments[0].name).toBe("n");
    expect(getDraft("a").images).toEqual([]);
  });

  it("forgets a key saved empty or dropped", () => {
    setDraft("a", { ...empty, text: "x" });
    setDraft("a", empty);
    expect(getDraft("a")).toEqual(empty);
    setDraft("b", { ...empty, text: "y" });
    dropDraft("b");
    expect(getDraft("b")).toEqual(empty);
  });

  it("keeps at most MAX_DRAFTS drafts, evicting the least recently written", () => {
    for (let i = 0; i < MAX_DRAFTS; i++) setDraft(`c${i}`, { ...empty, text: `t${i}` });
    // c0 is written again: it is now the most recent, c1 the oldest.
    setDraft("c0", { ...empty, text: "again" });
    setDraft("extra", { ...empty, text: "new" });

    expect(getDraft("c1").text).toBe("");
    expect(getDraft("c0").text).toBe("again");
    expect(getDraft("extra").text).toBe("new");
    expect(getDraft("c2").text).toBe("t2");
  });

  it("ignores a missing key", () => {
    setDraft(undefined, { ...empty, text: "x" });
    expect(getDraft(undefined)).toEqual(empty);
  });
});

describe("mergeRestoredText", () => {
  it("puts the restored text above the existing one, with a blank line", () => {
    expect(mergeRestoredText("typed since", "taken back")).toBe("taken back\n\ntyped since");
  });

  it("keeps whichever side is not empty", () => {
    expect(mergeRestoredText("", "taken back")).toBe("taken back");
    expect(mergeRestoredText("  \n", "taken back")).toBe("taken back");
    expect(mergeRestoredText("typed", "")).toBe("typed");
  });
});
