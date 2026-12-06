// @vitest-environment jsdom
import React, { createRef } from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, act } from "@testing-library/react";

// A draft per conversation, and the restore() handle: the composer keeps
// unsent text, images and documents under its draftKey, and nothing of one
// conversation's draft reaches another.

import QuestionInput from "./QuestionInput.jsx";
import {
  getDraft,
  queueRestore,
  resetComposerDrafts,
  setDraft,
  takeRestores,
} from "../shared/composerDrafts";

const IMG = "data:image/png;base64,AAAA";
// A real PNG signature plus filler: enough for the composer's byte check.
const PNG_BYTES = new Uint8Array([
  0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0x0d, 0x49, 0x48, 0x44, 0x52,
]);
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
  vi.unstubAllGlobals();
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
        // The backend deleted the pasted file: the caller passes no path.
        imagePaths: [""],
        attachments: [{ name: "r.pdf", path: "/docs/r.pdf" }],
      });
    });

    expect(box().value).toBe("take me back");
    expect(screen.getByAltText("attachment 1")).toBeTruthy();
    expect(screen.getByText("r.pdf")).toBeTruthy();
    expect(window.imageAPI.savePasted).toHaveBeenCalledWith(IMG);

    fireEvent.click(screen.getByLabelText("Send"));
    expect(onSend).toHaveBeenCalledWith(
      "take me back",
      [IMG],
      ["/data/pasted-new.png"],
      ["/docs/r.pdf"]
    );
  });

  it("never copies an image that comes with its path (picked from disk)", async () => {
    window.imageAPI = { savePasted: vi.fn(async () => "/data/copy.png") };
    const { ref, onSend } = renderWithRef();

    await act(async () => {
      await ref.current.restore({ text: "t", images: [IMG], imagePaths: ["/photos/me.png"] });
    });
    fireEvent.click(screen.getByLabelText("Send"));

    expect(window.imageAPI.savePasted).not.toHaveBeenCalled();
    expect(onSend).toHaveBeenCalledWith("t", [IMG], ["/photos/me.png"], []);
  });

  it("leaves the path empty when a pasted image cannot be saved again", async () => {
    window.imageAPI = { savePasted: vi.fn(async () => null) };
    const { ref, onSend } = renderWithRef();

    await act(async () => {
      await ref.current.restore({ text: "t", images: [IMG], imagePaths: [] });
    });
    fireEvent.click(screen.getByLabelText("Send"));

    expect(onSend).toHaveBeenCalledWith("t", [IMG], [""], []);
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
        imagePaths: [""],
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

  it("does not enforce the caps at restore, but a send refuses past them", async () => {
    const { ref, onSend } = renderWithRef({ maxImages: 1, maxAttachments: 1 });

    await act(async () => {
      await ref.current.restore({
        text: "t",
        images: [IMG, IMG],
        imagePaths: ["/1", "/2"],
        attachments: [
          { name: "a.pdf", path: "/a.pdf" },
          { name: "b.pdf", path: "/b.pdf" },
        ],
      });
    });
    expect(screen.getAllByAltText(/attachment/)).toHaveLength(2);

    fireEvent.click(screen.getByLabelText("Send"));
    expect(onSend).not.toHaveBeenCalled();
    expect(screen.getByRole("alert").textContent).toMatch(/1/);

    fireEvent.click(screen.getAllByLabelText(/remove/i)[0]);
    fireEvent.click(screen.getByLabelText("Send"));
    expect(onSend).not.toHaveBeenCalled();
  });

  it("waits for the original conversation's composer when it ends after the switch", async () => {
    let release;
    window.imageAPI = {
      savePasted: vi.fn(() => new Promise((resolve) => (release = () => resolve("/new.png")))),
    };
    const ref = createRef();
    const { rerender } = render(<QuestionInput ref={ref} draftKey="A" onSend={vi.fn()} />);
    type("typed in A");

    let pending;
    await act(async () => {
      pending = ref.current.restore({
        text: "taken back",
        images: [IMG],
        imagePaths: [""],
        attachments: [{ name: "a.pdf", path: "/a.pdf" }],
      });
    });
    // The user switches conversation while the image is being saved.
    rerender(<QuestionInput ref={ref} draftKey="B" onSend={vi.fn()} />);
    await act(async () => {
      release();
      await pending;
    });

    // Nothing reaches B, and nothing is written behind A's back (an empty
    // path never lands in a draft: the saved path is what waits).
    expect(box().value).toBe("");
    expect(screen.queryByText("a.pdf")).toBeNull();
    expect(getDraft("B").text).toBe("");

    // A's composer, back on screen, takes it above what was typed.
    await act(async () => {
      rerender(<QuestionInput ref={ref} draftKey="A" onSend={vi.fn()} />);
    });
    expect(box().value).toBe("taken back\n\ntyped in A");
    expect(screen.getByText("a.pdf")).toBeTruthy();
    expect(getDraft("A").imagePaths).toEqual(["/new.png"]);
  });
});

describe("QuestionInput queued restores", () => {
  it("a composer mounted after the queueing takes the content, and typing keeps it", async () => {
    window.imageAPI = { savePasted: vi.fn(async () => "/saved.png") };
    setDraft("A", { text: "draft", images: [], imagePaths: [], attachments: [] });
    // The take-back's answer comes while the user is elsewhere.
    queueRestore("A", {
      text: "taken back",
      images: [IMG],
      imagePaths: [""],
      attachments: [{ name: "a.pdf", path: "/a.pdf" }],
    });

    await act(async () => {
      render(<QuestionInput draftKey="A" onSend={vi.fn()} />);
    });

    expect(box().value).toBe("taken back\n\ndraft");
    expect(window.imageAPI.savePasted).toHaveBeenCalledWith(IMG);
    expect(screen.getByText("a.pdf")).toBeTruthy();
    // The first keystroke does not overwrite what came back.
    type("taken back\n\ndraft!");
    expect(getDraft("A").text).toBe("taken back\n\ndraft!");
    expect(getDraft("A").imagePaths).toEqual(["/saved.png"]);
    expect(takeRestores("A")).toEqual([]);
  });

  it("a mounted composer takes what is queued as it arrives, once", async () => {
    window.imageAPI = { savePasted: vi.fn(async () => "/saved.png") };
    await act(async () => {
      render(<QuestionInput draftKey="A" onSend={vi.fn()} />);
    });
    await act(async () => {
      queueRestore("A", { text: "back", images: [], imagePaths: [], attachments: [] });
    });
    expect(box().value).toBe("back");
    await act(async () => {
      queueRestore("B", { text: "not mine", images: [], imagePaths: [], attachments: [] });
    });
    expect(box().value).toBe("back");
    expect(takeRestores("B")).toHaveLength(1);
  });
});

describe("QuestionInput pasted images read after a switch", () => {
  it("lands in the draft of the conversation it was pasted in", async () => {
    let release;
    window.imageAPI = {
      savePasted: vi.fn(() => new Promise((resolve) => (release = () => resolve("/p.png")))),
    };
    const { rerender } = render(<QuestionInput draftKey="A" onSend={vi.fn()} />);
    const png = new File([PNG_BYTES], "p.png", { type: "image/png" });

    vi.stubGlobal(
      "createImageBitmap",
      vi.fn(async () => ({ close() {} }))
    );
    window.electron = { getFilePath: () => "" };
    await act(async () => {
      fireEvent.change(document.querySelector('input[type="file"]'), { target: { files: [png] } });
      await new Promise((r) => setTimeout(r, 50));
    });
    expect(window.imageAPI.savePasted).toHaveBeenCalled();

    rerender(<QuestionInput draftKey="B" onSend={vi.fn()} />);
    await act(async () => {
      release();
      await new Promise((r) => setTimeout(r, 20));
    });

    expect(screen.queryByAltText("attachment 1")).toBeNull();
    expect(getDraft("A").images).toHaveLength(1);
    expect(getDraft("A").imagePaths).toEqual(["/p.png"]);
    expect(getDraft("B").images).toEqual([]);
  });
});
