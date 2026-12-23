/**
 * The repositories of the Hugging Face mock (tools/inference-mock/hf_mock_server.py)
 * the specs download, and what Erudi reads from each once it is installed:
 * the capabilities the backend computes from the fixture's files
 * (`supports_tools` from the chat template, `supports_tools_wire` from the
 * engine's tool parser, `supports_vision` from a projector beside the
 * weights). backend/tests/test_hf_mock.py holds these links, the hold token
 * and the slow file's size to the mock.
 */

const TOOLS_NO_VISION = {
  supports_tools: true,
  supports_tools_wire: true,
  supports_vision: false,
};

/** The template model padded with zeros to 12 MiB: three of fsspec's 4 MiB reads. */
export const SLOW_SIZE = 12582912;
/** Every range of the slow model's weights past byte 0 holds on this token. */
export const SLOW_HOLD_TOKEN = "hf-slow";

export const HF_FIXTURES = {
  /** The reference model of the suite: tools and wire tools on, no vision. */
  reference: {
    link: "erudi-e2e/Erudi-Fixture-Template-GGUF",
    weights: ["erudi-fixture-template-f16.gguf"],
    capabilities: TOOLS_NO_VISION,
  },
  /** The strict Mistral v0.3 template: tools on, an empty answer between two user turns. */
  mistral: {
    link: "erudi-e2e/Erudi-Fixture-Mistral-GGUF",
    weights: ["erudi-fixture-mistral-f16.gguf"],
    capabilities: TOOLS_NO_VISION,
  },
  /** The template model with its projector: vision on. */
  vision: {
    link: "erudi-e2e/Erudi-Fixture-Vision-GGUF",
    weights: ["erudi-fixture-vision-f16.gguf", "mmproj-erudi-fixture-vision-f16.gguf"],
    capabilities: { ...TOOLS_NO_VISION, supports_vision: true },
  },
  /** Its weights' transfer holds on `SLOW_HOLD_TOKEN` once past the first range. */
  slow: {
    link: "erudi-e2e/Erudi-Fixture-Slow-GGUF",
    weights: ["erudi-fixture-slow-f16.gguf"],
    size: SLOW_SIZE,
    capabilities: TOOLS_NO_VISION,
  },
  /** Its weights answer 429 to the first GET, then are served. */
  rateLimited: {
    link: "erudi-e2e/Erudi-Fixture-RateLimited-GGUF",
    weights: ["erudi-fixture-ratelimited-f16.gguf"],
    capabilities: TOOLS_NO_VISION,
  },
  /** The MLX snapshot, for an app on the MLX engine (the CPU engine's search skips it). */
  mlx: {
    link: "erudi-e2e/Erudi-Fixture-MLX",
    weights: ["model.safetensors"],
    capabilities: TOOLS_NO_VISION,
  },
  /** The MLX snapshot declared a LLaVA 1.6: vision on, one image per request (MLX engine only). */
  mlxOneImage: {
    link: "erudi-e2e/Erudi-Fixture-OneImage-MLX",
    weights: ["model.safetensors"],
    capabilities: { ...TOOLS_NO_VISION, supports_vision: true },
  },
};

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
