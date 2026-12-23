// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { waitFor } from "@testing-library/react";

// index.jsx is the renderer bootstrap: it mounts <App /> into #root and fades
// out the static HTML loader. These tests pin the two entry conditions:
// document already parsed, document still loading (DOMContentLoaded deferred).

// `appError` makes the mocked App throw while it renders.
let appError = null;
vi.mock("./App.jsx", () => ({
  default: () => {
    if (appError) throw appError;
    return React.createElement("div", { "data-testid": "app-root" }, "APP");
  },
}));

const importBootstrap = async () => {
  vi.resetModules();
  await import("./index.jsx");
};

const setReadyState = (value) => {
  Object.defineProperty(document, "readyState", { value, configurable: true });
};

beforeEach(() => {
  document.body.innerHTML = '<div id="loader"></div><div id="root"></div>';
});

afterEach(() => {
  appError = null;
  vi.restoreAllMocks();
  setReadyState("complete");
  document.body.innerHTML = "";
});

describe("renderer bootstrap (index.jsx)", () => {
  it("mounts the app immediately and fades then removes the loader", async () => {
    setReadyState("complete");
    await importBootstrap();

    await waitFor(() => expect(document.querySelector('[data-testid="app-root"]')).toBeTruthy());
    // The fade is applied synchronously; the node is removed shortly after.
    await waitFor(() => expect(document.getElementById("loader")).toBeNull());
  });

  it("waits for DOMContentLoaded when the document is still loading", async () => {
    setReadyState("loading");
    await importBootstrap();

    // Nothing mounted yet: the bootstrap deferred to the DOMContentLoaded event.
    expect(document.querySelector('[data-testid="app-root"]')).toBeNull();
    expect(document.getElementById("loader").style.opacity).toBe("");

    document.dispatchEvent(new Event("DOMContentLoaded"));
    await waitFor(() => expect(document.querySelector('[data-testid="app-root"]')).toBeTruthy());
    await waitFor(() => expect(document.getElementById("loader")).toBeNull());
  });

  it("leaves a caught render error to the boundary's record, without React's console report", async () => {
    // main.js writes the window's console errors to the app log; React's
    // report of an error the boundary already recorded would be a second
    // record of one failure.
    const consoleError = vi.spyOn(console, "error").mockImplementation(() => {});
    appError = new Error("render failed");
    setReadyState("complete");
    await importBootstrap();

    await waitFor(() => expect(document.getElementById("root").childElementCount).toBe(1));
    const reportsOfTheError = consoleError.mock.calls.filter((args) => args.includes(appError));
    expect(reportsOfTheError).toEqual([]);
  });
});
