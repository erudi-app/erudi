// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent } from "@testing-library/react";

// #492 - the composer accepts documents and folders next to images. Documents
// never travel as bytes: the renderer knows the real filesystem path and the
// backend reads the file on the same machine, so the composer only has to
// collect paths, show a chip per file, and hand them to onSend.

import QuestionInput from "./QuestionInput.jsx";

const pdfFile = (name = "report.pdf") =>
  new File([new Uint8Array([37, 80, 68, 70])], name, { type: "application/pdf" });

const zipFile = () =>
  new File([new Uint8Array([80, 75])], "archive.zip", {
    type: "application/zip",
  });

const fileInput = () => document.querySelector('input[type="file"]');

beforeEach(() => {
  window.electron = { getFilePath: (file) => `/docs/${file.name}` };
});

afterEach(() => {
  cleanup();
  delete window.electron;
  delete window.imageAPI;
});

describe("QuestionInput document attachments (#492)", () => {
  it("accepts a .pdf as a chip and sends its path", () => {
    const onSend = vi.fn();
    render(<QuestionInput placeholder="ask" onSend={onSend} />);

    fireEvent.change(fileInput(), { target: { files: [pdfFile()] } });

    expect(screen.getByText("report.pdf")).toBeTruthy();

    fireEvent.click(screen.getByLabelText("Send"));
    expect(onSend).toHaveBeenCalledWith("", [], [], ["/docs/report.pdf"]);
  });

  it("rejects an unsupported file type instead of attaching it", () => {
    render(<QuestionInput placeholder="ask" onSend={vi.fn()} />);

    fireEvent.change(fileInput(), { target: { files: [zipFile()] } });

    expect(screen.getByRole("alert").textContent).toMatch(/file type isn't supported/);
    expect(screen.queryByText("archive.zip")).toBeNull();
  });

  it("rejects a document with no path on disk", () => {
    window.electron = { getFilePath: () => "" };
    render(<QuestionInput placeholder="ask" onSend={vi.fn()} />);

    fireEvent.change(fileInput(), { target: { files: [pdfFile()] } });

    expect(screen.getByRole("alert").textContent).toMatch(/has no file on disk/);
    expect(screen.queryByText("report.pdf")).toBeNull();
  });

  it("rejects a document over the size cap", () => {
    render(<QuestionInput placeholder="ask" onSend={vi.fn()} />);

    const big = pdfFile();
    Object.defineProperty(big, "size", { value: 51 * 1024 * 1024 });
    fireEvent.change(fileInput(), { target: { files: [big] } });

    expect(screen.getByRole("alert").textContent).toMatch(/too large \(max 50 MB\)/);
    expect(screen.queryByText("report.pdf")).toBeNull();
  });

  it("removes an attached document from its chip", () => {
    const onSend = vi.fn();
    render(<QuestionInput placeholder="ask" onSend={onSend} />);

    fireEvent.change(fileInput(), { target: { files: [pdfFile()] } });
    fireEvent.click(screen.getByLabelText("Remove file"));

    expect(screen.queryByText("report.pdf")).toBeNull();
    // Nothing left to send: the send button stays disabled.
    expect(screen.getByLabelText("Send").disabled).toBe(true);
  });

  it("caps the number of attached documents", () => {
    render(<QuestionInput placeholder="ask" onSend={vi.fn()} maxAttachments={1} />);

    fireEvent.change(fileInput(), {
      target: { files: [pdfFile("a.pdf"), pdfFile("b.pdf")] },
    });

    expect(screen.getByText("a.pdf")).toBeTruthy();
    expect(screen.queryByText("b.pdf")).toBeNull();
    expect(screen.getByRole("alert").textContent).toBe("You can attach up to 1 file at a time.");
  });

  it("accepts documents even when the model cannot read images", () => {
    const onSend = vi.fn();
    render(<QuestionInput placeholder="ask" onSend={onSend} canAttachImages={false} />);

    fireEvent.change(fileInput(), { target: { files: [pdfFile()] } });

    expect(screen.getByText("report.pdf")).toBeTruthy();
    fireEvent.click(screen.getByLabelText("Send"));
    expect(onSend).toHaveBeenCalledWith("", [], [], ["/docs/report.pdf"]);
  });

  describe("an image on a model that cannot read images", () => {
    const png = () =>
      new File([new Uint8Array([0x89, 0x50, 0x4e, 0x47])], "photo.png", { type: "image/png" });
    const drop = (files) =>
      fireEvent.drop(screen.getByPlaceholderText("ask").closest("div"), {
        dataTransfer: { files, items: [] },
      });

    it("says why nothing was attached when a PNG is dropped", async () => {
      render(<QuestionInput placeholder="ask" onSend={vi.fn()} canAttachImages={false} />);

      drop([png()]);

      expect((await screen.findByRole("alert")).textContent).toMatch(/cannot read images/);
      expect(screen.queryByAltText("attachment 1")).toBeNull();
    });

    it("lets rich text paste as text: no preventDefault, no message", () => {
      render(<QuestionInput placeholder="ask" onSend={vi.fn()} canAttachImages={false} />);
      const image = { kind: "file", type: "image/png", getAsFile: () => png() };
      const event = new Event("paste", { bubbles: true, cancelable: true });
      event.clipboardData = { items: [image], getData: () => "A1\tB1" };

      screen.getByPlaceholderText("ask").dispatchEvent(event);

      expect(event.defaultPrevented).toBe(false);
      expect(screen.queryByRole("alert")).toBeNull();
    });

    it("shows the document refusal rather than the vision notice", async () => {
      render(<QuestionInput placeholder="ask" onSend={vi.fn()} canAttachImages={false} />);

      drop([png(), zipFile()]);

      expect((await screen.findByRole("alert")).textContent).toMatch(/file type isn't supported/);
    });

    it("clears the notice when the model changes", async () => {
      const { rerender } = render(
        <QuestionInput placeholder="ask" onSend={vi.fn()} canAttachImages={false} />
      );
      drop([png()]);
      await screen.findByRole("alert");

      rerender(<QuestionInput placeholder="ask" onSend={vi.fn()} canAttachImages />);

      expect(screen.queryByRole("alert")).toBeNull();
    });

    it("clears the notice once a message is sent", async () => {
      render(<QuestionInput placeholder="ask" onSend={vi.fn()} canAttachImages={false} />);
      drop([png()]);
      await screen.findByRole("alert");

      fireEvent.change(screen.getByPlaceholderText("ask"), { target: { value: "hello" } });
      fireEvent.click(screen.getByLabelText("Send"));

      expect(screen.queryByRole("alert")).toBeNull();
    });

    it("uses the plural wording for several models", async () => {
      render(
        <QuestionInput placeholder="ask" onSend={vi.fn()} canAttachImages={false} severalModels />
      );
      drop([png()]);

      expect((await screen.findByRole("alert")).textContent).toMatch(/None of the selected/);
    });

    it("attaches the document of a mixed drop and still says why the image was not", async () => {
      render(<QuestionInput placeholder="ask" onSend={vi.fn()} canAttachImages={false} />);

      drop([png(), new File(["hello"], "notes.txt", { type: "text/plain" })]);

      expect((await screen.findByRole("alert")).textContent).toMatch(/cannot read images/);
      expect(screen.getByText("notes.txt")).toBeTruthy();
      expect(screen.queryByAltText("attachment 1")).toBeNull();
    });
  });

  it("attaches a dropped folder by its path and lets the backend walk it", () => {
    const onSend = vi.fn();
    render(<QuestionInput placeholder="ask" onSend={onSend} />);

    const folder = new File([], "dossier", { type: "" });
    fireEvent.drop(screen.getByPlaceholderText("ask").closest("div"), {
      dataTransfer: {
        files: [folder],
        items: [
          {
            kind: "file",
            getAsFile: () => folder,
            webkitGetAsEntry: () => ({ isDirectory: true }),
          },
        ],
      },
    });

    expect(screen.getByText("dossier")).toBeTruthy();
    fireEvent.click(screen.getByLabelText("Send"));
    expect(onSend).toHaveBeenCalledWith("", [], [], ["/docs/dossier"]);
  });

  it("clears the attachments once the question is sent", () => {
    render(<QuestionInput placeholder="ask" onSend={vi.fn()} />);

    fireEvent.change(fileInput(), { target: { files: [pdfFile()] } });
    fireEvent.click(screen.getByLabelText("Send"));

    expect(screen.queryByText("report.pdf")).toBeNull();
  });
});
