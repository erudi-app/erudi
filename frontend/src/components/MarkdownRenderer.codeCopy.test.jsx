// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, afterEach, vi } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor } from "@testing-library/react";

import MarkdownRenderer from "./MarkdownRenderer.jsx";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

const mockClipboard = () => {
  const writeText = vi.fn().mockResolvedValue(undefined);
  Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
  return writeText;
};

describe("MarkdownRenderer code", () => {
  it("renders an inline code span as <code> inside the paragraph, never in a <pre>", () => {
    const { container } = render(<MarkdownRenderer content="a `x` b" />);

    expect(container.querySelector("pre")).toBeNull();
    expect(container.querySelector("p code").textContent).toBe("x");
    expect(screen.queryByRole("button", { name: "Copy code" })).toBeNull();
  });

  it("renders a fenced block as exactly one <pre> holding the code", () => {
    const { container } = render(<MarkdownRenderer content={"```js\nlet y = 1;\n```"} />);

    expect(container.querySelectorAll("pre")).toHaveLength(1);
    expect(container.querySelector("pre pre")).toBeNull();
    expect(container.querySelector("pre code").textContent).toBe("let y = 1;\n");
    expect(container.querySelector("p pre")).toBeNull();
  });

  it("renders a fenced block without a language the same way", () => {
    const { container } = render(<MarkdownRenderer content={"```\nplain\n```"} />);

    expect(container.querySelectorAll("pre")).toHaveLength(1);
  });

  it("copies exactly the code of the block: no fences, no language label", async () => {
    const writeText = mockClipboard();
    render(<MarkdownRenderer content={"Intro\n\n```python\nprint('a')\nprint('b')\n```\n"} />);

    const button = screen.getByRole("button", { name: "Copy code" });
    fireEvent.click(button);

    expect(writeText).toHaveBeenCalledWith("print('a')\nprint('b')");
    await waitFor(() => expect(button.getAttribute("title")).toBe("Copied"));
  });

  it("announces the copy to screen readers in a polite live region", async () => {
    mockClipboard();
    const { container } = render(<MarkdownRenderer content={"```\ncode\n```"} />);
    const region = container.querySelector('[aria-live="polite"]');
    expect(region.textContent).toBe("");

    fireEvent.click(screen.getByRole("button", { name: "Copy code" }));
    await waitFor(() => expect(region.textContent).toBe("Copied"));
  });

  it("keeps the button clear of the first line and hides typography's backticks", () => {
    const { container } = render(<MarkdownRenderer content={"`x`\n\n```\ncode\n```"} />);

    expect(container.querySelector("pre").className).toContain("pr-12");
    const prose = container.firstChild.className;
    expect(prose).toContain("prose-code:before:content-none");
    expect(prose).toContain("prose-code:after:content-none");
  });

  it("gives each block its own copy button", () => {
    const writeText = mockClipboard();
    render(<MarkdownRenderer content={"```\none\n```\n\ntext\n\n```\ntwo\n```"} />);

    const buttons = screen.getAllByRole("button", { name: "Copy code" });
    expect(buttons).toHaveLength(2);
    fireEvent.click(buttons[1]);
    expect(writeText).toHaveBeenCalledWith("two");
  });
});
