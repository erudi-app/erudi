/**
 * The test side of the inference mock's control directory
 * (tools/inference-mock/README.md, "Holds and the control directory"), against
 * files written the way mock_server.py writes them.
 */
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { readJournal, releaseHold, waitForHold } from "./mockControl";

let dir;
beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), "erudi-mock-control-"));
});
afterEach(() => {
  fs.rmSync(dir, { recursive: true, force: true });
});

// mock_server.py: a temporary file renamed onto held-<token>.
function hold(token, request, pid = 4242) {
  const partial = path.join(dir, `.held-${token}.${pid}.1`);
  fs.writeFileSync(partial, JSON.stringify({ pid, token, request }));
  fs.renameSync(partial, path.join(dir, `held-${token}`));
}

describe("waitForHold", () => {
  it("answers the hold once the mock writes it", async () => {
    setTimeout(() => hold("first", "aaa"), 150);
    const held = await waitForHold(dir, "first", { timeoutMs: 5000, intervalMs: 20 });
    expect(held).toEqual({ pid: 4242, token: "first", request: "aaa" });
  });

  it("never answers the same hold twice: a replayed token waits for its new hold", async () => {
    // The ids already answered are kept per token for the whole run, so a
    // spec cannot forget to pass them (a regenerate replays the token).
    hold("replayed", "old");
    expect((await waitForHold(dir, "replayed", { timeoutMs: 5000, intervalMs: 20 })).request).toBe(
      "old"
    );
    await expect(waitForHold(dir, "replayed", { timeoutMs: 200, intervalMs: 20 })).rejects.toThrow(
      /held-replayed/
    );
    setTimeout(() => hold("replayed", "new"), 150);
    const held = await waitForHold(dir, "replayed", { timeoutMs: 5000, intervalMs: 20 });
    expect(held.request).toBe("new");
  });

  it("has no option to bring an answered hold back", async () => {
    hold("strict", "one");
    await waitForHold(dir, "strict", { timeoutMs: 5000, intervalMs: 20 });
    await expect(
      waitForHold(dir, "strict", { seen: new Set(), timeoutMs: 200, intervalMs: 20 })
    ).rejects.toThrow(/held-strict/);
  });

  it("times out naming the token", async () => {
    await expect(waitForHold(dir, "t9", { timeoutMs: 200, intervalMs: 20 })).rejects.toThrow(
      /held-t9/
    );
  });

  it("refuses a token the mock would refuse", async () => {
    await expect(waitForHold(dir, "../x", { timeoutMs: 10 })).rejects.toThrow(/token/);
    expect(() => releaseHold(dir, "a b")).toThrow(/token/);
  });
});

describe("releaseHold", () => {
  it("writes release-<token> whole, leaving no temporary file behind", () => {
    releaseHold(dir, "t1");
    expect(fs.readdirSync(dir)).toEqual(["release-t1"]);
  });

  it("refuses to run without a control directory", () => {
    expect(() => releaseHold(null, "t1")).toThrow(/ERUDI_MOCK_CONTROL_DIR/);
  });
});

describe("readJournal", () => {
  it("merges every mock's journal in time order and skips a line still being written", () => {
    fs.writeFileSync(
      path.join(dir, "journal-llama-1.ndjson"),
      JSON.stringify({ t: 1, event: "spawn", mode: "llama" }) +
        "\n" +
        JSON.stringify({ t: 3, event: "request", plan: "text" }) +
        "\n" +
        '{"t": 4, "event": "resp'
    );
    fs.writeFileSync(
      path.join(dir, "journal-llama-2.ndjson"),
      JSON.stringify({ t: 2, event: "hold", state: "held" }) + "\n"
    );
    fs.writeFileSync(path.join(dir, "held-x"), "{}");
    const records = readJournal(dir);
    expect(records.map((r) => r.event)).toEqual(["spawn", "hold", "request"]);
  });

  it("reads an absent directory as no record", () => {
    expect(readJournal(path.join(dir, "missing"))).toEqual([]);
  });
});
