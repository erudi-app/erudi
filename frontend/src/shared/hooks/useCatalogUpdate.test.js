// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, renderHook } from "@testing-library/react";
import { useCatalogUpdate } from "./useCatalogUpdate";

// The backend applied a newer model catalog (#403). The page never moves its
// cards under a user who is reading it: it waits until they look elsewhere.

let emit;
let unsubscribe;
const updated = { event: "catalog_updated", sequence: 1790000060 };

beforeEach(() => {
  unsubscribe = vi.fn();
  window.backendAPI = {
    onBackendEvent: (callback) => {
      emit = callback;
      return unsubscribe;
    },
  };
});

afterEach(() => {
  cleanup();
  delete window.backendAPI;
  vi.restoreAllMocks();
});

const looking = (yes) => vi.spyOn(document, "hasFocus").mockReturnValue(yes);

describe("useCatalogUpdate", () => {
  it("reloads at once when the window is not the one in use", () => {
    looking(false);
    const reload = vi.fn();
    renderHook(() => useCatalogUpdate(reload));
    emit(updated);
    expect(reload).toHaveBeenCalledTimes(1);
  });

  it("waits for the user to look elsewhere, then reloads once", () => {
    looking(true);
    const reload = vi.fn();
    renderHook(() => useCatalogUpdate(reload));
    window.dispatchEvent(new Event("blur"));
    emit(updated);
    emit(updated);
    expect(reload).not.toHaveBeenCalled();
    window.dispatchEvent(new Event("blur"));
    window.dispatchEvent(new Event("blur"));
    expect(reload).toHaveBeenCalledTimes(1);
  });

  it("leaves the backend's other events alone, and lets go when the page closes", () => {
    looking(false);
    const reload = vi.fn();
    const { unmount } = renderHook(() => useCatalogUpdate(reload));
    emit({ event: "ready" });
    expect(reload).not.toHaveBeenCalled();
    looking(true);
    emit(updated);
    unmount();
    expect(unsubscribe).toHaveBeenCalledTimes(1);
    window.dispatchEvent(new Event("blur"));
    expect(reload).not.toHaveBeenCalled();
  });

  it("does nothing without the app's bridge (a page opened in a browser)", () => {
    delete window.backendAPI;
    expect(() => renderHook(() => useCatalogUpdate(vi.fn()))).not.toThrow();
  });
});
