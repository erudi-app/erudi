// @vitest-environment jsdom
import React, { createRef } from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, act } from "@testing-library/react";

// A draft per conversation, and the restore() handle: the composer keeps
// unsent text, images and documents under its draftKey, and nothing of one
// conversation's draft reaches another.

import QuestionInput from "./QuestionInput.jsx";
import { getDraft, resetComposerDrafts, setDraft } from "../shared/composerDrafts";

const IMG = "data:image/png;base64,AAAA";
const box = () => screen.getByRole("textbox");
const type = (text) => fireEvent.change(box(), { target: { value: text } });

beforeEach(() => {
  resetComposerDrafts();
  window.electron = { getFilePath: (file) => `/docs/${file.name}` };
});

afterEach(() => {
  cleanup();
  delete window.electron;
  delete window.imageAPI;
});

describe("QuestionInput drafts", () => {
  it("does not carry text, images or documents from one conversation to another", () => {
    const onSend = vi.fn();
    setDraft("A", {
      text: "typed in A",
      images: [IMG],
      imagePaths: ["/a.png"],
      attachments: [{ name: "a.pdf", path: "/a.pdf" }],
    });
    const { rerender } = render(<QuestionInput draftKey="A" onSend={onSend} />);
    expect(box().value).toBe("typed in A");
    expect(screen.getByText("a.pdf")).toBeTruthy();

    rerender(<QuestionInput draftKey="B" onSend={onSend} />);
    expect(box().value).toBe("");
    expect(screen.queryByText("a.pdf")).toBeNull();
    expect(screen.queryByAltText("attachment 1")).toBeNull();

    // A send in B carries nothing of A.
    type("hello B");
    fireEvent.click(screen.getByLabelText("Send"));
    expect(onSend).toHaveBeenCalledWith("hello B", [], [], []);

    // Back in A: the draft, attachments included, is still there.
    rerender(<QuestionInput draftKey="A" onSend={onSend} />);
    expect(box().value).toBe("typed in A");
    expect(screen.getByText("a.pdf")).toBeTruthy();
    expect(screen.getByAltText("attachment 1")).toBeTruthy();
    expect(getDraft("B").text).toBe("");
  });

  it("saves what is typed and attached under its key, and a send empties it", () => {
    render(<QuestionInput draftKey="7" onSend={vi.fn()} />);

    type("half a thought");
    expect(getDraft("7").text).toBe("half a thought");

    fireEvent.change(document.querySelector('input[type="file"]'), {
      target: {
        files: [new File([new Uint8Array([37, 80, 68, 70])], "r.pdf", { type: "application/pdf" })],
      },
    });
    expect(getDraft(7).attachments).toEqual([{ name: "r.pdf", path: "/docs/r.pdf" }]);

    fireEvent.click(screen.getByLabelText("Send"));
    expect(getDraft("7")).toEqual({ text: "", images: [], imagePaths: [], attachments: [] });
  });

  it("keeps nothing without a draftKey", () => {
    render(<QuestionInput onSend={vi.fn()} />);
    type("x");
    expect(getDraft(undefined).text).toBe("");
  });
});

describe("QuestionInput restore()", () => {
  const renderWithRef = (props = {}) => {
    const ref = createRef();
    const onSend = vi.fn();
    render(<QuestionInput ref={ref} draftKey="7" onSend={onSend} {...props} />);
    return { ref, onSend };
  };

  it("puts the text, the images and the documents back, and a send emits them", async () => {
    window.imageAPI = { savePasted: vi.fn(async () => "/data/pasted-new.png") };
    const { ref, onSend } = renderWithRef();

    await act(async () => {
      await ref.current.restore({
        text: "take me back",
        images: [IMG],
        imagePaths: ["/data/pasted-old.png"],
        attachments: [{ name: "r.pdf", path: "/docs/r.pdf" }],
      });
    });

    expect(box().value).toBe("take me back");
    expect(screen.getByAltText("attachment 1")).toBeTruthy();
    expect(screen.getByText("r.pdf")).toBeTruthy();
    // Every image is saved again: the preload cannot tell whether a path exists.
    expect(window.imageAPI.savePasted).toHaveBeenCalledWith(IMG);

    fireEvent.click(screen.getByLabelText("Send"));
    expect(onSend).toHaveBeenCalledWith(
      "take me back",
      [IMG],
      ["/data/pasted-new.png"],
      ["/docs/r.pdf"]
    );
  });

  it("keeps the old path when the image cannot be saved again", async () => {
    window.imageAPI = { savePasted: vi.fn(async () => null) };
    const { ref, onSend } = renderWithRef();

    await act(async () => {
      await ref.current.restore({ text: "t", images: [IMG], imagePaths: ["/old.png"] });
    });
    fireEvent.click(screen.getByLabelText("Send"));

    expect(onSend).toHaveBeenCalledWith("t", [IMG], ["/old.png"], []);
  });

  it("merges with a draft: restored text above, documents and images appended", async () => {
    window.imageAPI = { savePasted: vi.fn(async () => "/new.png") };
    setDraft("7", {
      text: "typed since",
      images: ["data:image/png;base64,BBBB"],
      imagePaths: ["/b.png"],
      attachments: [{ name: "b.pdf", path: "/b.pdf" }],
    });
    const { ref, onSend } = renderWithRef();

    await act(async () => {
      await ref.current.restore({
        text: "taken back",
        images: [IMG],
        imagePaths: ["/a.png"],
        attachments: [{ name: "a.pdf", path: "/a.pdf" }],
      });
    });

    expect(box().value).toBe("taken back\n\ntyped since");
    fireEvent.click(screen.getByLabelText("Send"));
    expect(onSend).toHaveBeenCalledWith(
      "taken back\n\ntyped since",
      ["data:image/png;base64,BBBB", IMG],
      ["/b.png", "/new.png"],
      ["/b.pdf", "/a.pdf"]
    );
  });

  it("does not enforce the caps: a send is where they are checked", async () => {
    window.imageAPI = { savePasted: vi.fn(async () => "/p.png") };
    const { ref } = renderWithRef({ maxImages: 1 });

    await act(async () => {
      await ref.current.restore({ text: "t", images: [IMG, IMG], imagePaths: ["/1", "/2"] });
    });

    expect(screen.getAllByAltText(/attachment/)).toHaveLength(2);
  });
});
