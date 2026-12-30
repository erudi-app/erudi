// @vitest-environment jsdom
import { describe, expect, it, vi } from "vitest";
import { renderHook } from "@testing-library/react";
import useEveryPanelSettings from "./useEveryPanelSettings";

const side = (values, { saveFailed = false, tools = true } = {}) => ({
  settings: { values, saveFailed, setField: vi.fn() },
  model: { supports_tools: tools, supports_tools_wire: tools },
});
const read = (...sides) => renderHook(() => useEveryPanelSettings(sides)).result.current;

describe("the settings of every panel", () => {
  it("shares a value, says two differ, and knows none while one is not read", () => {
    const low = { reasoning_effort: "low" };
    expect(read(side(low), side(low)).values.reasoning_effort).toBe("low");
    expect(read(side(low), side({ reasoning_effort: "high" })).values.reasoning_effort).toBe(
      undefined
    );
    expect(read(side(low), side({ reasoning_effort: null })).values.reasoning_effort).toBe(null);
    expect(read().values.reasoning_effort).toBe(null);
  });

  it("says whether all, some or none of the models can search the web", () => {
    const can = side({});
    const cannot = side({}, { tools: false });
    expect(read(can, can)).toMatchObject({ webSearchPartial: false, webSearchReason: null });
    expect(read(can, cannot)).toMatchObject({ webSearchPartial: true, webSearchReason: null });
    expect(read(cannot, cannot)).toMatchObject({
      webSearchPartial: false,
      webSearchReason: "incapable",
    });
  });
});
