import { describe, it, expect } from "vitest";
import { transformAppStartupInfo } from "./hardwareTransform";

// transformAppStartupInfo feeds the app-startup hardware readout and the
// size window the Models page judges every model against (#86). Two behaviours matter and must not drift:
// a null/undefined payload returns a safe zeroed "unknown" shape (never throws,
// never yields undefined scores the UI would render as NaN), and a real payload
// is mapped field-for-field with the recommended param window preserved.

describe("transformAppStartupInfo", () => {
  it("returns a safe zeroed 'unknown' shape when data is missing", () => {
    for (const empty of [null, undefined]) {
      expect(transformAppStartupInfo(empty)).toEqual({
        backend_type: "unknown",
        global_inference_score: 0,
        global_inference_label: "Unknown",
        raw_inference_score: 0,
        recommended_param_min: null,
        recommended_param_max: null,
        largest_model_gb: null,
      });
    }
  });

  it("maps a full payload field-for-field", () => {
    const out = transformAppStartupInfo({
      backend_type: "cuda",
      global_inference_score: 82,
      global_inference_label: "Fast",
      raw_inference_score: 71,
      recommended_param_min: 4,
      recommended_param_max: 8,
      largest_model_gb: 12.9,
      // A backend-only key never reaches the UI object.
      secret_backend_only_field: "leak",
    });

    expect(out).toEqual({
      backend_type: "cuda",
      global_inference_score: 82,
      global_inference_label: "Fast",
      raw_inference_score: 71,
      recommended_param_min: 4,
      recommended_param_max: 8,
      largest_model_gb: 12.9,
    });
  });
});
