import React, { useEffect, useState } from "react";
import { Outlet, useLocation } from "react-router-dom";
import Sidebar from "./Sidebar";
import SearchPalette from "./SearchPalette";
import { isSearchShortcut } from "../utils/shortcuts";

// Another dialog is open (the welcome dialog, a confirmation, an error...):
// the shortcut leaves it alone, so Escape keeps closing the dialog on top.
const anotherDialogOpen = () =>
  Boolean(document.querySelector('[aria-modal="true"]:not([data-testid="search-palette"])'));

/**
 * The frame of every page: the sidebar on the left, the page beside it, and
 * the search palette, opened by the sidebar's Search and by ⌘K (macOS) or
 * Ctrl+K (Windows, Linux) from anywhere in the window; the shortcut closes it
 * again. While it is open the sidebar and the page are inert (out of reach of
 * the keyboard and the mouse), and any change of page closes it (a link, the
 * back button, a notification's click).
 */
export default function AppLayout() {
  const location = useLocation();
  const [searchOpen, setSearchOpen] = useState(false);
  // Closed by any change of page, adjusted while rendering.
  const [seenLocation, setSeenLocation] = useState(location.key);
  if (seenLocation !== location.key) {
    setSeenLocation(location.key);
    setSearchOpen(false);
  }

  useEffect(() => {
    const onKeyDown = (event) => {
      if (!isSearchShortcut(event)) return;
      if (anotherDialogOpen()) return;
      event.preventDefault();
      setSearchOpen((open) => !open);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  return (
    <div className="flex h-screen overflow-hidden">
      <div inert={searchOpen} className="flex flex-1 min-w-0 h-full">
        <Sidebar onOpenSearch={() => setSearchOpen(true)} />
        <div className="flex-1 min-w-0 h-full overflow-hidden">
          <Outlet />
        </div>
      </div>
      <SearchPalette isOpen={searchOpen} onClose={() => setSearchOpen(false)} />
    </div>
  );
}
