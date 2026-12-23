/**
 * Provisioning: a model installed through the app's real download path,
 * against the Hugging Face mock the launcher points `HF_ENDPOINT` at, so a
 * spec starts from exactly a user's state (plan #739 §3.4).
 *
 * `provisionModel(api)` downloads the reference fixture by its repository id
 * (`POST /llms/download/huggingface`, the route the Explore search's Download
 * button calls), waits for the job to complete, then for the row to be final:
 * `local` 1 and the three capabilities the backend computes from the files
 * once the job has completed (`supports_tools`, `supports_tools_wire`,
 * `supports_vision`), checked against what the fixture declares. It answers
 * the installed row.
 */
import { HF_FIXTURES } from "./hfFixtures";

const CAPABILITIES = ["supports_tools", "supports_tools_wire", "supports_vision"];

export class DownloadFailedError extends Error {
  constructor(job) {
    super(
      `download job ${job.id} ended ${job.status}` +
        (job.error_code ? ` (code ${job.error_code})` : "") +
        (job.error_message ? `: ${job.error_message}` : "")
    );
    this.name = "DownloadFailedError";
    this.status = job.status;
    this.job = job;
  }
}

async function sleep(ms) {
  await new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Poll `GET /llms/downloads/{jobId}/status` until the job ends. A `completed`
 * job is answered; a `failed` or `cancelled` one throws `DownloadFailedError`
 * at once.
 * @param {ReturnType<import("./backendApi").createBackendApi>} api
 * @param {number} jobId
 * @param {{timeoutMs?: number, intervalMs?: number}} [options]
 */
export async function waitForDownload(api, jobId, { timeoutMs = 120000, intervalMs = 250 } = {}) {
  const deadline = Date.now() + timeoutMs;
  let last = null;
  for (;;) {
    last = await api.get(`/llms/downloads/${jobId}/status`);
    if (last.status === "completed") return last;
    if (last.status === "failed" || last.status === "cancelled") {
      throw new DownloadFailedError(last);
    }
    if (Date.now() >= deadline) {
      throw new Error(
        `download job ${jobId}: still ${last.status} at ${last.progress}% after ${timeoutMs} ms`
      );
    }
    await sleep(intervalMs);
  }
}

/**
 * Poll `GET /llms/{llmId}` until the row is installed (`local` 1) and its
 * three capabilities are computed (none left `null`).
 * @param {ReturnType<import("./backendApi").createBackendApi>} api
 * @param {number} llmId
 * @param {{timeoutMs?: number, intervalMs?: number}} [options]
 */
export async function waitForFinalModel(api, llmId, { timeoutMs = 60000, intervalMs = 250 } = {}) {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const row = await api.get(`/llms/${llmId}`);
    if (row.local === 1 && CAPABILITIES.every((name) => row[name] !== null)) return row;
    if (Date.now() >= deadline) {
      const seen = CAPABILITIES.map((name) => `${name}=${row[name]}`).join(", ");
      throw new Error(
        `model ${llmId} not final after ${timeoutMs} ms (local=${row.local}, ${seen})`
      );
    }
    await sleep(intervalMs);
  }
}

/**
 * Install `fixture` (one of `HF_FIXTURES`) through the app's download path and
 * answer its final row; throws when the row's capabilities differ from the
 * fixture's.
 * @param {ReturnType<import("./backendApi").createBackendApi>} api
 * @param {{fixture?: object, name?: string, timeoutMs?: number, intervalMs?: number}} [options]
 */
export async function provisionModel(
  api,
  { fixture = HF_FIXTURES.reference, name, timeoutMs = 120000, intervalMs = 250 } = {}
) {
  const job = await api.post("/llms/download/huggingface", {
    link: fixture.link,
    name: name ?? null,
    type: null,
    param_size: null,
    quantized: true,
    category: "general",
    published_at: null,
  });
  const done = await waitForDownload(api, job.id, { timeoutMs, intervalMs });
  const row = await waitForFinalModel(api, done.local_model_id, { timeoutMs, intervalMs });
  const wrong = CAPABILITIES.filter((c) => row[c] !== fixture.capabilities[c]);
  if (wrong.length) {
    throw new Error(
      `${fixture.link} installed with ` +
        wrong
          .map((c) => `${c}=${row[c]} (the fixture declares ${fixture.capabilities[c]})`)
          .join(", ")
    );
  }
  return row;
}

export class EmbeddingModelError extends Error {
  constructor(message) {
    super(message);
    this.name = "EmbeddingModelError";
  }
}

const EMBEDDING_STATUS = "/knowledge_base/embedding-model/status";

/**
 * The knowledge base's embedding model, available: on Windows and Linux it
 * ships with the app; on macOS it is downloaded on demand, which the gate of
 * the Knowledge Base pages asks a user for (`POST
 * /knowledge_base/embedding-model/download`, from the Hugging Face mock).
 * Answers the final status; throws `EmbeddingModelError` when the download
 * fails or outlasts `timeoutMs`. download.spec.js and kb.spec.js drive the
 * gate itself; a spec that only needs an assistant calls this.
 * @param {ReturnType<import("./backendApi").createBackendApi>} api
 * @param {{timeoutMs?: number, intervalMs?: number}} [options]
 */
export async function provideEmbeddingModel(api, { timeoutMs = 60000, intervalMs = 250 } = {}) {
  let status = await api.get(EMBEDDING_STATUS);
  if (status.available) return status;
  await api.post("/knowledge_base/embedding-model/download", {});
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    status = await api.get(EMBEDDING_STATUS);
    if (status.available) return status;
    if (status.error && !status.downloading) {
      throw new EmbeddingModelError(`the embedding model download failed: ${status.error}`);
    }
    if (Date.now() >= deadline) {
      throw new EmbeddingModelError(
        `the embedding model is not available after ${timeoutMs} ms` +
          ` (downloading=${status.downloading})`
      );
    }
    await sleep(intervalMs);
  }
}

export class KnowledgeBaseFailedError extends Error {
  constructor(llmId, status) {
    super(
      `knowledge base of assistant ${llmId} ended ${status.status}` +
        (status.error_code ? ` (code ${status.error_code})` : "") +
        (status.error_message ? `: ${status.error_message}` : "")
    );
    this.name = "KnowledgeBaseFailedError";
    this.status = status;
  }
}

/**
 * A Knowledge Base assistant on `baseModel` (an installed row), built through
 * the app's real path (`POST /knowledge_base/create`, the Create Assistant
 * page's request) from the documents `paths` (absolute, on this machine),
 * once its job is `completed` (`GET /knowledge_base/{id}/status`); answers the
 * assistant's row. A plain conversation carries no tool (backend
 * `kb_mode.plan_turn`, #129): a turn has tool steps only on an assistant whose
 * model carries tools (`supports_tools` and `supports_tools_wire`, inherited
 * from its base), which then gets the calculator and the knowledge-base
 * search. The embedding model is provided first, as the Create Assistant page
 * asks a Mac user to (`provideEmbeddingModel`). Throws when the job fails, and
 * when the assistant would carry none.
 * @param {ReturnType<import("./backendApi").createBackendApi>} api
 * @param {{id: number}} baseModel
 * @param {{name: string, paths: string[], timeoutMs?: number, intervalMs?: number}} options
 */
export async function provisionKnowledgeBaseAssistant(
  api,
  baseModel,
  { name, paths, timeoutMs = 120000, intervalMs = 250 }
) {
  await provideEmbeddingModel(api, { timeoutMs, intervalMs });
  const created = await api.post("/knowledge_base/create", {
    selectedModel: baseModel.id,
    modelName: name,
    description: "",
    paths,
  });
  const llmId = created.model_id;
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const status = await api.get(`/knowledge_base/${llmId}/status`);
    if (status.status === "completed") break;
    if (status.status === "failed") throw new KnowledgeBaseFailedError(llmId, status);
    if (Date.now() >= deadline) {
      throw new Error(
        `knowledge base of assistant ${llmId}: still ${status.status} after ${timeoutMs} ms`
      );
    }
    await sleep(intervalMs);
  }
  const row = await api.get(`/llms/${llmId}`);
  const missing = ["supports_tools", "supports_tools_wire"].filter((c) => row[c] !== true);
  if (missing.length) {
    throw new Error(
      `assistant ${llmId} carries no tools: ` + missing.map((c) => `${c}=${row[c]}`).join(", ")
    );
  }
  return row;
}
