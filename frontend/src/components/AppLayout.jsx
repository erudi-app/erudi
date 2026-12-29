import React, { useEffect, useState } from "react";
import { Outlet } from "react-router-dom";
import Sidebar from "./Sidebar";
import SearchPalette from "./SearchPalette";
import { isSearchShortcut } from "../utils/shortcuts";

/**
 * The frame of every page: the sidebar on the left, the page beside it, and
 * the search palette, opened by the sidebar's Search and by ⌘K / Ctrl+K from
 * anywhere in the window (the shortcut closes it again).
 */
export default function AppLayout() {
  const [searchOpen, setSearchOpen] = useState(false);

  useEffect(() => {
    const onKeyDown = (event) => {
      if (!isSearchShortcut(event)) return;
      event.preventDefault();
      setSearchOpen((open) => !open);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  return (
    <div className="flex h-screen overflow-hidden">
      <Sidebar onOpenSearch={() => setSearchOpen(true)} />
      <div className="flex-1 min-w-0 h-full overflow-hidden">
        <Outlet />
      </div>
      <SearchPalette isOpen={searchOpen} onClose={() => setSearchOpen(false)} />
    </div>
  );
}
