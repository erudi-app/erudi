/**
 * The cloud provider double of a spec (`tools/inference-mock/provider_mock_server.py`),
 * a process the spec starts and stops: both protocols, on this computer. `[CLOUD:...]`
 * in a question steers its answer. Any Python 3 runs it (the launcher's own is on the PATH).
 */
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { pollUntil } from "./poll";

const SERVER = path.resolve(__dirname, "../../../tools/inference-mock/provider_mock_server.py");
const PYTHON = process.platform === "win32" ? "python" : "python3";

/** The key the double accepts. */
export const PROVIDER_KEY = "sk-mock-provider-key-0000";

/**
 * Starts the double, its port file and journal in `folder`.
 * @returns {Promise<{openaiUrl: string, anthropicUrl: string,
 *   requests: () => object[], stop: () => Promise<void>}>} `requests` are those
 *   it was sent so far, `{method, path, body}`, never their headers.
 */
export async function startProviderMock(folder) {
  fs.mkdirSync(folder, { recursive: true });
  const portFile = path.join(folder, "provider.port");
  const journal = path.join(folder, "provider.ndjson");
  fs.rmSync(portFile, { force: true });
  const child = spawn(PYTHON, [SERVER, "--port-file", portFile, "--journal", journal], {
    stdio: "ignore",
  });
  let failure = null;
  child.once("error", (error) => {
    failure = error;
  });
  const exited = new Promise((resolve) => child.once("close", resolve));
  const port = await pollUntil(
    async () => {
      if (failure) throw failure;
      return fs.existsSync(portFile) ? Number(fs.readFileSync(portFile, "utf8")) || null : null;
    },
    { timeoutMs: 20_000, what: "the provider double's port" }
  );
  return {
    openaiUrl: `http://127.0.0.1:${port}/v1`,
    anthropicUrl: `http://127.0.0.1:${port}/anthropic`,
    requests: () =>
      fs.existsSync(journal)
        ? fs
            .readFileSync(journal, "utf8")
            .split("\n")
            .filter(Boolean)
            .map((line) => JSON.parse(line))
        : [],
    stop: async () => {
      child.kill();
      await exited;
    },
  };
}
