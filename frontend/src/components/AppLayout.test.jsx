// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, act } from "@testing-library/react";
import { Link, MemoryRouter, Route, Routes } from "react-router-dom";

// The frame of every page: the sidebar, the page, and the search palette,
// opened by the sidebar's Search and by the shortcut (Ctrl+K here: jsdom is
// no Mac) from anywhere, never over another dialog, closed by a change of
// page; the sidebar and the page are inert while it is open.

vi.mock("./Sidebar", () => ({
  default: ({ onOpenSearch }) => <button onClick={onOpenSearch}>sidebar-search</button>,
}));
vi.mock("./SearchPalette", () => ({
  default: ({ isOpen, onClose }) =>
    isOpen ? (
      <div data-testid="search-palette" aria-modal="true">
        <button onClick={onClose}>palette-open</button>
      </div>
    ) : null,
}));

import AppLayout from "./AppLayout";

function Page({ dialog = false }) {
  return (
    <>
      <p>the page</p>
      <Link to="/other">go-elsewhere</Link>
      {dialog && <div role="dialog" aria-modal="true" />}
    </>
  );
}

const renderLayout = ({ dialog = false } = {}) =>
  render(
    <MemoryRouter initialEntries={["/page"]}>
      <Routes>
        <Route element={<AppLayout />}>
          <Route path="/page" element={<Page dialog={dialog} />} />
          <Route path="/other" element={<p>the other page</p>} />
        </Route>
      </Routes>
    </MemoryRouter>
  );

const press = (init = {}) => {
  const event = new KeyboardEvent("keydown", {
    key: "k",
    code: "KeyK",
    ctrlKey: true,
    bubbles: true,
    cancelable: true,
    ...init,
  });
  act(() => {
    window.dispatchEvent(event);
  });
  return event;
};
const paletteOpen = () => screen.queryByText("palette-open") !== null;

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
    expect(paletteOpen()).toBe(false);
  });

  it("opens and closes the palette with the shortcut, once per press", () => {
    renderLayout();
    expect(press().defaultPrevented).toBe(true);
    expect(paletteOpen()).toBe(true);
    // A held key repeats: the palette does not blink.
    press({ repeat: true });
    expect(paletteOpen()).toBe(true);
    press();
    expect(paletteOpen()).toBe(false);
  });

  it("leaves a plain K, and the shortcut over another dialog, to the page", () => {
    renderLayout({ dialog: true });
    fireEvent.keyDown(window, { key: "k", code: "KeyK" });
    const event = press();
    expect(event.defaultPrevented).toBe(false);
    expect(paletteOpen()).toBe(false);
  });

  it("makes the sidebar and the page inert while the palette is open", () => {
    renderLayout();
    const frame = screen.getByText("the page").closest("[inert]");
    expect(frame).toBeNull();
    press();
    expect(screen.getByText("the page").closest("[inert]")).not.toBeNull();
    expect(screen.getByText("sidebar-search").closest("[inert]")).not.toBeNull();
    expect(screen.getByText("palette-open").closest("[inert]")).toBeNull();
  });

  it("closes the palette when the page changes", () => {
    renderLayout();
    press();
    // A navigation the palette did not make (the back button, a
    // notification's click): here a link of the page.
    fireEvent.click(screen.getByText("go-elsewhere"));
    expect(screen.getByText("the other page")).toBeTruthy();
    expect(paletteOpen()).toBe(false);
  });
});
