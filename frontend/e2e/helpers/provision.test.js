import { afterEach, describe, expect, it } from "vitest";
import http from "node:http";
import { createBackendApi as createApi } from "./backendApi";

// The backend refuses every request without the launch's session token (#89).
const createBackendApi = (url) => createApi(url, { sessionToken: "t".repeat(43) });
import { HF_FIXTURES, hfRequests } from "./hfFixtures";
import {
  DownloadFailedError,
  EmbeddingModelError,
  KnowledgeBaseFailedError,
  provideEmbeddingModel,
  provisionKnowledgeBaseAssistant,
  provisionModel,
  waitForDownload,
  waitForFinalModel,
} from "./provision";

let servers = [];

function serve(handler) {
  return new Promise((resolve) => {
    const server = http.createServer(handler);
    servers.push(server);
    server.listen(0, "127.0.0.1", () => resolve(`http://127.0.0.1:${server.address().port}`));
  });
}

afterEach(async () => {
  await Promise.all(servers.map((s) => new Promise((resolve) => s.close(resolve))));
  servers = [];
});

function json(res, status, payload) {
  res.writeHead(status, { "Content-Type": "application/json" });
  res.end(JSON.stringify(payload));
}

function readBody(req) {
  return new Promise((resolve) => {
    let body = "";
    req.on("data", (chunk) => (body += chunk));
    req.on("end", () => resolve(body ? JSON.parse(body) : null));
  });
}

/**
 * A backend whose download job goes pending -> running -> completed, and
 * whose row gets its capabilities one poll after the job completed (the
 * backend probes them after it commits `completed`).
 */
function fakeBackend({
  terminal = "completed",
  capabilities = HF_FIXTURES.reference.capabilities,
} = {}) {
  const state = { statusPolls: 0, rowPolls: 0, posted: null };
  const handler = async (req, res) => {
    if (req.method === "POST" && req.url === "/erudi/llms/download/huggingface") {
      state.posted = await readBody(req);
      return json(res, 200, { id: 7, local_model_id: 42, status: "pending", progress: 0 });
    }
    if (req.url === "/erudi/llms/downloads/7/status") {
      state.statusPolls += 1;
      const status = state.statusPolls < 3 ? "running" : terminal;
      return json(res, 200, {
        id: 7,
        local_model_id: terminal === "completed" ? 42 : null,
        status,
        progress: status === "running" ? 50 : 100,
        error_message: terminal === "failed" ? "boom" : null,
        error_code: terminal === "failed" ? "network" : null,
      });
    }
    if (req.url === "/erudi/llms/42") {
      state.rowPolls += 1;
      const probed = state.rowPolls > 1;
      return json(res, 200, {
        id: 42,
        local: 1,
        link: "/root/data/models/42",
        supports_tools: probed ? capabilities.supports_tools : null,
        supports_tools_wire: probed ? capabilities.supports_tools_wire : null,
        supports_vision: probed ? capabilities.supports_vision : null,
      });
    }
    return json(res, 404, { detail: "no" });
  };
  return { state, handler };
}

describe("provisionModel", () => {
  it("downloads by link and answers the final row once its capabilities are computed", async () => {
    const backend = fakeBackend();
    const api = createBackendApi(await serve(backend.handler));
    const row = await provisionModel(api, { intervalMs: 5 });
    expect(backend.state.posted).toMatchObject({
      link: HF_FIXTURES.reference.link,
      quantized: true,
    });
    expect(row).toMatchObject({ id: 42, local: 1, ...HF_FIXTURES.reference.capabilities });
    expect(backend.state.rowPolls).toBe(2);
  });

  it("fails at once on a failed job, with its code", async () => {
    const backend = fakeBackend({ terminal: "failed" });
    const api = createBackendApi(await serve(backend.handler));
    const error = await provisionModel(api, { intervalMs: 5 }).catch((e) => e);
    expect(error).toBeInstanceOf(DownloadFailedError);
    expect(error.status).toBe("failed");
    expect(error.message).toContain("network");
    expect(backend.state.statusPolls).toBe(3);
  });

  it("fails on capabilities that differ from the fixture's", async () => {
    const backend = fakeBackend({
      capabilities: { ...HF_FIXTURES.reference.capabilities, supports_vision: true },
    });
    const api = createBackendApi(await serve(backend.handler));
    await expect(provisionModel(api, { intervalMs: 5 })).rejects.toThrow(/supports_vision/);
  });
});

describe("waitForDownload", () => {
  it("throws at once on a cancelled job", async () => {
    const backend = fakeBackend({ terminal: "cancelled" });
    const api = createBackendApi(await serve(backend.handler));
    const error = await waitForDownload(api, 7, { intervalMs: 5 }).catch((e) => e);
    expect(error).toBeInstanceOf(DownloadFailedError);
    expect(error.status).toBe("cancelled");
  });

  it("gives up after its timeout, naming the job", async () => {
    const api = createBackendApi(
      await serve((req, res) => json(res, 200, { id: 9, status: "running", progress: 1 }))
    );
    await expect(waitForDownload(api, 9, { timeoutMs: 50, intervalMs: 5 })).rejects.toThrow(
      /download job 9/
    );
  });
});

describe("waitForFinalModel", () => {
  it("waits for local 1 and the three capabilities", async () => {
    const backend = fakeBackend();
    const api = createBackendApi(await serve(backend.handler));
    const row = await waitForFinalModel(api, 42, { intervalMs: 5 });
    expect(row.supports_tools_wire).toBe(true);
  });
});

/**
 * A backend whose knowledge-base job goes pending -> indexing -> `terminal`,
 * for the assistant row `row` it creates from the base model 42.
 */
function fakeKnowledgeBase({
  terminal = "completed",
  row = {},
  embedding = { available: true },
  downloadError = null,
} = {}) {
  const state = { statusPolls: 0, posted: null, embeddingDownloads: 0, embeddingPolls: 0 };
  const handler = async (req, res) => {
    if (req.url === "/erudi/knowledge_base/embedding-model/status") {
      state.embeddingPolls += 1;
      // The download, once asked, runs two polls before it lands or fails.
      if (state.embeddingDownloads && state.embeddingPolls > 2) {
        return json(res, 200, {
          available: !downloadError,
          downloading: false,
          error: downloadError,
        });
      }
      return json(res, 200, {
        downloading: state.embeddingDownloads > 0,
        error: null,
        ...embedding,
      });
    }
    if (req.method === "POST" && req.url === "/erudi/knowledge_base/embedding-model/download") {
      state.embeddingDownloads += 1;
      return json(res, 200, { started: true });
    }
    if (req.method === "POST" && req.url === "/erudi/knowledge_base/create") {
      if (!embedding.available && !state.embeddingDownloads) {
        return json(res, 200, { msg: "created", model_id: 44 });
      }
      state.posted = await readBody(req);
      return json(res, 200, { msg: "created", model_id: 43 });
    }
    if (req.url === "/erudi/knowledge_base/43/status") {
      state.statusPolls += 1;
      const status = state.statusPolls < 3 ? "indexing" : terminal;
      return json(res, 200, {
        status,
        error_message: terminal === "failed" ? "no text" : null,
        error_code: terminal === "failed" ? "nothing_indexed" : null,
      });
    }
    if (req.url === "/erudi/llms/43") {
      return json(res, 200, {
        id: 43,
        local: 1,
        is_attached_to_kb: true,
        supports_tools: true,
        supports_tools_wire: true,
        ...row,
      });
    }
    return json(res, 404, { detail: "no" });
  };
  return { state, handler };
}

describe("provideEmbeddingModel", () => {
  it("asks nothing where the embedding model ships with the app", async () => {
    const backend = fakeKnowledgeBase();
    const api = createBackendApi(await serve(backend.handler));
    expect(await provideEmbeddingModel(api, { intervalMs: 5 })).toMatchObject({ available: true });
    expect(backend.state.embeddingDownloads).toBe(0);
  });

  it("downloads it the way the gate does, and waits until it is there (macOS)", async () => {
    const backend = fakeKnowledgeBase({ embedding: { available: false } });
    const api = createBackendApi(await serve(backend.handler));
    expect(await provideEmbeddingModel(api, { intervalMs: 5 })).toMatchObject({ available: true });
    expect(backend.state.embeddingDownloads).toBe(1);
  });

  it("fails with the backend's error when the download fails", async () => {
    const backend = fakeKnowledgeBase({
      embedding: { available: false },
      downloadError: "the Hub did not answer",
    });
    const api = createBackendApi(await serve(backend.handler));
    const error = await provideEmbeddingModel(api, { intervalMs: 5 }).catch((e) => e);
    expect(error).toBeInstanceOf(EmbeddingModelError);
    expect(error.message).toContain("the Hub did not answer");
  });
});

describe("provisionKnowledgeBaseAssistant", () => {
  it("provides the embedding model first, as the Create Assistant page asks a Mac user to", async () => {
    const backend = fakeKnowledgeBase({ embedding: { available: false } });
    const api = createBackendApi(await serve(backend.handler));
    const row = await provisionKnowledgeBaseAssistant(
      api,
      { id: 42 },
      { name: "Notes", paths: ["/data/notes.txt"], intervalMs: 5 }
    );
    expect(backend.state.embeddingDownloads).toBe(1);
    expect(row).toMatchObject({ id: 43 });
  });

  it("creates the assistant from the base model and answers its row once indexed", async () => {
    const backend = fakeKnowledgeBase();
    const api = createBackendApi(await serve(backend.handler));
    const row = await provisionKnowledgeBaseAssistant(
      api,
      { id: 42 },
      { name: "Notes", paths: ["/data/notes.txt"], intervalMs: 5 }
    );
    expect(backend.state.posted).toEqual({
      selectedModel: 42,
      modelName: "Notes",
      description: "",
      paths: ["/data/notes.txt"],
    });
    expect(backend.state.statusPolls).toBe(3);
    expect(row).toMatchObject({ id: 43, is_attached_to_kb: true });
  });

  it("fails at once on a failed job, with its code", async () => {
    const backend = fakeKnowledgeBase({ terminal: "failed" });
    const api = createBackendApi(await serve(backend.handler));
    const error = await provisionKnowledgeBaseAssistant(
      api,
      { id: 42 },
      { name: "Notes", paths: ["/x"], intervalMs: 5 }
    ).catch((e) => e);
    expect(error).toBeInstanceOf(KnowledgeBaseFailedError);
    expect(error.message).toContain("nothing_indexed");
  });

  it("fails when the assistant would not carry tools: its turns would have no tool step", async () => {
    const backend = fakeKnowledgeBase({ row: { supports_tools_wire: null } });
    const api = createBackendApi(await serve(backend.handler));
    await expect(
      provisionKnowledgeBaseAssistant(api, { id: 42 }, { name: "N", paths: ["/x"], intervalMs: 5 })
    ).rejects.toThrow(/supports_tools_wire/);
  });

  it("gives up after its timeout, naming the assistant", async () => {
    const api = createBackendApi(
      await serve(async (req, res) => {
        if (req.url.endsWith("/embedding-model/status")) return json(res, 200, { available: true });
        return req.method === "POST"
          ? json(res, 200, { model_id: 44 })
          : json(res, 200, { status: "indexing" });
      })
    );
    await expect(
      provisionKnowledgeBaseAssistant(
        api,
        { id: 42 },
        { name: "N", paths: ["/x"], timeoutMs: 50, intervalMs: 5 }
      )
    ).rejects.toThrow(/assistant 44/);
  });
});

describe("hfRequests", () => {
  it("keeps the Hugging Face mock's requests under a path", () => {
    const journal = [
      { mock: "hf", event: "request", path: "/api/models", status: 200 },
      { mock: "hf", event: "request", path: "/a/b/resolve/main/x.gguf", status: 429 },
      { mock: "hf", event: "start", port: 1 },
      { event: "request", path: "/a/b/resolve/main/x.gguf", plan: "text" },
    ];
    expect(hfRequests(journal).map((r) => r.status)).toEqual([200, 429]);
    expect(hfRequests(journal, "/a/b/resolve/")).toHaveLength(1);
  });
});
