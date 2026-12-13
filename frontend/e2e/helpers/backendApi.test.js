import { afterEach, describe, expect, it } from "vitest";
import http from "node:http";
import { BackendApiError, createBackendApi } from "./backendApi";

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

function readBody(req) {
  return new Promise((resolve) => {
    let body = "";
    req.on("data", (chunk) => (body += chunk));
    req.on("end", () => resolve(body));
  });
}

describe("createBackendApi", () => {
  it("prefixes /erudi and follows the trailing-slash redirect", async () => {
    const seen = [];
    const url = await serve((req, res) => {
      seen.push(req.url);
      if (req.url === "/erudi/health") {
        res.writeHead(307, { Location: "/erudi/health/" });
        return res.end();
      }
      res.writeHead(200, { "Content-Type": "application/json" });
      return res.end(JSON.stringify({ status: "ok", db: "ok" }));
    });
    const api = createBackendApi(url);
    expect(await api.get("/health")).toEqual({ status: "ok", db: "ok" });
    expect(seen).toEqual(["/erudi/health", "/erudi/health/"]);
  });

  it("sends JSON bodies and reads JSON answers", async () => {
    const url = await serve(async (req, res) => {
      const body = await readBody(req);
      res.writeHead(201, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ method: req.method, type: req.headers["content-type"], body }));
    });
    const api = createBackendApi(url);
    const answer = await api.post("/conversations/", { title: "t" });
    expect(answer).toEqual({
      method: "POST",
      type: "application/json",
      body: JSON.stringify({ title: "t" }),
    });
    expect((await api.delete("/conversations/1")).method).toBe("DELETE");
  });

  it("raises an error carrying the status and the body", async () => {
    const url = await serve((req, res) => {
      res.writeHead(404, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ code: "CONVERSATION_NOT_FOUND" }));
    });
    const api = createBackendApi(url);
    const error = await api.get("/conversations/999").catch((e) => e);
    expect(error).toBeInstanceOf(BackendApiError);
    expect(error.status).toBe(404);
    expect(error.body).toEqual({ code: "CONVERSATION_NOT_FOUND" });
    expect(error.message).toContain("GET /erudi/conversations/999");
  });

  it("answers the text of a response that is not JSON", async () => {
    const url = await serve((req, res) => {
      res.writeHead(200, { "Content-Type": "text/plain" });
      res.end("plain");
    });
    expect(await createBackendApi(url).get("/x")).toBe("plain");
  });
});
