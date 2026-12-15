// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, afterEach } from "vitest";
import { render, screen, cleanup } from "@testing-library/react";
import Tooltip from "./Tooltip";

afterEach(cleanup);

describe("Tooltip", () => {
  it("wraps its trigger and renders the content for hover display", () => {
    render(
      <Tooltip content="More info">
        <button>Trigger</button>
      </Tooltip>
    );
    expect(screen.getByText("Trigger")).toBeTruthy();
    const bubble = screen.getByText("More info").parentElement;
    expect(bubble.className).toContain("group-hover:opacity-100");
  });
});
