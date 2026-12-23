/**
 * The repositories of the Hugging Face mock (tools/inference-mock/hf_mock_server.py)
 * the specs download, and what Erudi reads from each once it is installed:
 * the capabilities the backend computes from the fixture's files
 * (`supports_tools` from the chat template, `supports_tools_wire` from the
 * engine's tool parser, `supports_vision` from a projector beside the GGUF
 * weights, or the `vision_config` of an MLX snapshot's `config.json`).
 * backend/tests/test_hf_mock.py holds these links, the hold token and the
 * slow file's size to the mock.
 *
 * Each engine installs its own format only: the llama.cpp engines (Windows,
 * Linux) GGUF files, the MLX engine (macOS) MLX snapshots. The launcher names
 * the engine of the run (`ERUDI_E2E_ENGINE`, scripts/ci/launch_packaged_app.py),
 * and `HF_FIXTURES` holds that engine's fixtures, one per role, so a spec reads
 * `HF_FIXTURES.reference` whatever the OS.
 */

const TOOLS_NO_VISION = {
  supports_tools: true,
  supports_tools_wire: true,
  supports_vision: false,
};
const TOOLS_AND_VISION = { ...TOOLS_NO_VISION, supports_vision: true };

/** The slow weights padded with zeros to 12 MiB: three of fsspec's 4 MiB reads. */
export const SLOW_SIZE = 12582912;
/** Every range of the slow model's weights past byte 0 holds on this token. */
export const SLOW_HOLD_TOKEN = "hf-slow";

/** The GGUF fixtures, for the llama.cpp engines. */
const GGUF_FIXTURES = {
  /** The reference model of the suite: tools and wire tools on, no vision. */
  reference: {
    link: "erudi-e2e/Erudi-Fixture-Template-GGUF",
    format: "gguf",
    weights: ["erudi-fixture-template-f16.gguf"],
    capabilities: TOOLS_NO_VISION,
  },
  /** The strict Mistral v0.3 template: tools on, an empty answer between two user turns. */
  mistral: {
    link: "erudi-e2e/Erudi-Fixture-Mistral-GGUF",
    format: "gguf",
    weights: ["erudi-fixture-mistral-f16.gguf"],
    capabilities: TOOLS_NO_VISION,
  },
  /** The template model with its projector: vision on. */
  vision: {
    link: "erudi-e2e/Erudi-Fixture-Vision-GGUF",
    format: "gguf",
    weights: ["erudi-fixture-vision-f16.gguf", "mmproj-erudi-fixture-vision-f16.gguf"],
    capabilities: TOOLS_AND_VISION,
  },
  /** Its weights' transfer holds on `SLOW_HOLD_TOKEN` once past the first range. */
  slow: {
    link: "erudi-e2e/Erudi-Fixture-Slow-GGUF",
    format: "gguf",
    weights: ["erudi-fixture-slow-f16.gguf"],
    size: SLOW_SIZE,
    capabilities: TOOLS_NO_VISION,
  },
  /** Its weights answer 429 to the first GET, then are served. */
  rateLimited: {
    link: "erudi-e2e/Erudi-Fixture-RateLimited-GGUF",
    format: "gguf",
    weights: ["erudi-fixture-ratelimited-f16.gguf"],
    capabilities: TOOLS_NO_VISION,
  },
};

/** The MLX snapshots, for the MLX engine: the same roles, and a one-image family. */
const MLX_FIXTURES = {
  reference: {
    link: "erudi-e2e/Erudi-Fixture-MLX",
    format: "mlx",
    weights: ["model.safetensors"],
    capabilities: TOOLS_NO_VISION,
  },
  /** The Mistral v0.3 template, which mlx-vlm parses with its `mistral` tool parser. */
  mistral: {
    link: "erudi-e2e/Erudi-Fixture-Mistral-MLX",
    format: "mlx",
    weights: ["model.safetensors"],
    capabilities: TOOLS_NO_VISION,
  },
  /** A Qwen2-VL snapshot: vision on, several images per request. */
  vision: {
    link: "erudi-e2e/Erudi-Fixture-Vision-MLX",
    format: "mlx",
    weights: ["model.safetensors"],
    capabilities: TOOLS_AND_VISION,
  },
  slow: {
    link: "erudi-e2e/Erudi-Fixture-Slow-MLX",
    format: "mlx",
    weights: ["model.safetensors"],
    size: SLOW_SIZE,
    capabilities: TOOLS_NO_VISION,
  },
  rateLimited: {
    link: "erudi-e2e/Erudi-Fixture-RateLimited-MLX",
    format: "mlx",
    weights: ["model.safetensors"],
    capabilities: TOOLS_NO_VISION,
  },
  /** A LLaVA 1.6 snapshot: vision on, a family mlx-vlm serves one image per request. */
  oneImage: {
    link: "erudi-e2e/Erudi-Fixture-OneImage-MLX",
    format: "mlx",
    weights: ["model.safetensors"],
    capabilities: TOOLS_AND_VISION,
  },
};

export const FIXTURES_BY_ENGINE = { llama: GGUF_FIXTURES, mlx: MLX_FIXTURES };

/**
 * The engine an end-to-end run drives, from the launcher's `ERUDI_E2E_ENGINE`:
 * `mlx` or `llama`. Unset (a launcher that names none) is `llama`; any other
 * value is refused, so a typo never installs the wrong format.
 * @param {Record<string, string | undefined>} env
 * @returns {"llama" | "mlx"}
 */
export function engineOf(env) {
  const engine = env.ERUDI_E2E_ENGINE || "llama";
  if (!(engine in FIXTURES_BY_ENGINE)) {
    throw new Error(`ERUDI_E2E_ENGINE=${engine}: one of ${Object.keys(FIXTURES_BY_ENGINE)}`);
  }
  return engine;
}

/** The engine of this run. */
export const E2E_ENGINE = engineOf(process.env);
/** This run's engine's fixtures, by role. */
export const HF_FIXTURES = FIXTURES_BY_ENGINE[E2E_ENGINE];
/** The other engine's fixtures: this engine's search never lists them. */
export const OTHER_ENGINE_FIXTURES = FIXTURES_BY_ENGINE[E2E_ENGINE === "mlx" ? "llama" : "mlx"];

/**
 * The requests the Hugging Face mock journaled (`mock: "hf"` records of
 * `readJournal`), optionally only those whose path starts with `prefix`.
 * @param {object[]} journal - `readJournal(controlDir)`.
 * @param {string} [prefix]
 * @returns {{method: string, path: string, status: number, query?: string, range?: string}[]}
 */
export function hfRequests(journal, prefix = "") {
  return journal.filter(
    (r) => r.mock === "hf" && r.event === "request" && r.path.startsWith(prefix)
  );
}
