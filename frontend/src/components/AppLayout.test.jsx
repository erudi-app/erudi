// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, act } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";

// The frame of every page: the sidebar, the page, and the search palette,
// opened by the sidebar's Search and by ⌘K / Ctrl+K from anywhere.

vi.mock("./Sidebar", () => ({
  default: ({ onOpenSearch }) => <button onClick={onOpenSearch}>sidebar-search</button>,
}));
vi.mock("./SearchPalette", () => ({
  default: ({ isOpen, onClose }) =>
    isOpen ? <button onClick={onClose}>palette-open</button> : null,
}));

import AppLayout from "./AppLayout";

const renderLayout = () =>
  render(
    <MemoryRouter initialEntries={["/page"]}>
      <Routes>
        <Route element={<AppLayout />}>
          <Route path="/page" element={<p>the page</p>} />
        </Route>
      </Routes>
    </MemoryRouter>
  );

afterEach(cleanup);

describe("AppLayout", () => {
  it("shows the page beside the sidebar", () => {
    renderLayout();
    expect(screen.getByText("the page")).toBeTruthy();
    expect(screen.getByText("sidebar-search")).toBeTruthy();
  });

  it("opens the palette from the sidebar, and it closes", () => {
    renderLayout();
    fireEvent.click(screen.getByText("sidebar-search"));
    fireEvent.click(screen.getByText("palette-open"));
    expect(screen.queryByText("palette-open")).toBeNull();
  });

  it.each([{ metaKey: true }, { ctrlKey: true }])(
    "opens and closes the palette with the shortcut (%o)",
    (modifier) => {
      renderLayout();
      const press = () => {
        const event = new KeyboardEvent("keydown", {
          key: "k",
          bubbles: true,
          cancelable: true,
          ...modifier,
        });
        act(() => {
          window.dispatchEvent(event);
        });
        return event;
      };
      expect(press().defaultPrevented).toBe(true);
      expect(screen.getByText("palette-open")).toBeTruthy();
      press();
      expect(screen.queryByText("palette-open")).toBeNull();
    }
  );

  it("leaves a plain K to the page", () => {
    renderLayout();
    fireEvent.keyDown(window, { key: "k" });
    expect(screen.queryByText("palette-open")).toBeNull();
  });
});
