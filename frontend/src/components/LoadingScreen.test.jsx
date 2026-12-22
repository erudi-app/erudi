// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, afterEach } from "vitest";
import { render, screen, cleanup } from "@testing-library/react";
import LoadingScreen from "./LoadingScreen.jsx";

afterEach(cleanup);

describe("LoadingScreen", () => {
  // The phase names the backend emits (backend/run.py, the lifespan); the
  // generic "Starting" line for an absent phase: App.test.jsx.
  it("shows a human label for the current phase, crash recovery included", () => {
    const { rerender } = render(<LoadingScreen phase="preparing_database" firstRun={false} />);
    expect(screen.getByText(/Preparing the database/i)).toBeTruthy();
    rerender(<LoadingScreen phase="recovering_database" firstRun={false} />);
    expect(screen.getByText(/Recovering the database/i)).toBeTruthy();
  });

  it("shows the first-launch hint only on first run", () => {
    const { rerender } = render(<LoadingScreen phase="starting" firstRun={true} />);
    expect(screen.getByText(/First launch/i)).toBeTruthy();
    rerender(<LoadingScreen phase="starting" firstRun={false} />);
    expect(screen.queryByText(/First launch/i)).toBeNull();
  });
});
