import { describe, expect, it } from "vitest";
import { FIXTURES_BY_ENGINE, engineOf } from "./hfFixtures";

describe("engineOf", () => {
  it("reads the engine the launcher names, llama.cpp when it names none", () => {
    expect(engineOf({ ERUDI_E2E_ENGINE: "mlx" })).toBe("mlx");
    expect(engineOf({ ERUDI_E2E_ENGINE: "llama" })).toBe("llama");
    expect(engineOf({})).toBe("llama");
  });

  it("refuses any other value rather than install the wrong format", () => {
    expect(() => engineOf({ ERUDI_E2E_ENGINE: "MLX" })).toThrow(/ERUDI_E2E_ENGINE=MLX/);
  });
});

describe("FIXTURES_BY_ENGINE", () => {
  it("gives each engine every role the specs install, in its own format", () => {
    const roles = ["reference", "mistral", "vision", "slow", "rateLimited"];
    for (const [engine, format] of [
      ["llama", "gguf"],
      ["mlx", "mlx"],
    ]) {
      const fixtures = FIXTURES_BY_ENGINE[engine];
      for (const role of roles) {
        expect(fixtures[role].format, `${engine} ${role}`).toBe(format);
        expect(fixtures[role].capabilities, `${engine} ${role}`).toEqual(
          FIXTURES_BY_ENGINE.llama[role].capabilities
        );
      }
    }
    // The one-image family exists on the MLX engine only.
    expect(FIXTURES_BY_ENGINE.mlx.oneImage.capabilities.supports_vision).toBe(true);
    expect(FIXTURES_BY_ENGINE.llama.oneImage).toBeUndefined();
  });

  it("names every repository once", () => {
    const links = Object.values(FIXTURES_BY_ENGINE).flatMap((f) =>
      Object.values(f).map((x) => x.link)
    );
    expect(new Set(links).size).toBe(links.length);
  });
});
