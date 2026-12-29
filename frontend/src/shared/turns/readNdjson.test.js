import { describe, it, expect, afterEach } from "vitest";
import { readChunk, readNdjson } from "./readNdjson";
import {
  isFromBackendStop,
  markBackendStopping,
  resetBackendStopping,
} from "../../utils/backendStopping";

const enc = new TextEncoder();

// A body whose reader serves the given strings one chunk each.
const bodyOf = (...chunks) => {
  let i = 0;
  return {
    getReader: () => ({
      read: async () =>
        i < chunks.length
          ? { done: false, value: enc.encode(chunks[i++]) }
          : { done: true, value: undefined },
    }),
  };
};

describe("readNdjson", () => {
  it("hands over one line per \\n, across chunk boundaries", async () => {
    const lines = [];
    await readNdjson(bodyOf('{"a":1}\n{"b', '":2}\n', '{"c":3}\n'), (l) => void lines.push(l));
    expect(lines).toEqual(['{"a":1}', '{"b":2}', '{"c":3}']);
  });

  it("splits a chunk holding several lines", async () => {
    const lines = [];
    await readNdjson(bodyOf("one\ntwo\nthree\n"), (l) => void lines.push(l));
    expect(lines).toEqual(["one", "two", "three"]);
  });

  it("hands over a trailing line without its newline, and skips a blank tail", async () => {
    const lines = [];
    await readNdjson(bodyOf("one\ntrailing"), (l) => void lines.push(l));
    expect(lines).toEqual(["one", "trailing"]);

    const clean = [];
    await readNdjson(bodyOf("one\n", "  "), (l) => void clean.push(l));
    expect(clean).toEqual(["one"]);
  });

  it("stops when the callback returns true and reads nothing after it", async () => {
    const lines = [];
    let reads = 0;
    const body = {
      getReader: () => ({
        read: async () => {
          reads += 1;
          if (reads === 1) return { done: false, value: enc.encode("done\nafter\n") };
          throw new Error("read past the stop");
        },
      }),
    };
    await readNdjson(body, (l) => {
      lines.push(l);
      return l === "done";
    });
    expect(lines).toEqual(["done"]);
  });

  it("reassembles a multi-byte character split across chunks", async () => {
    const bytes = enc.encode("héllo\n");
    const body = {
      getReader: () => {
        let served = false;
        let rest = false;
        return {
          read: async () => {
            if (!served) {
              served = true;
              return { done: false, value: bytes.slice(0, 2) };
            }
            if (!rest) {
              rest = true;
              return { done: false, value: bytes.slice(2) };
            }
            return { done: true, value: undefined };
          },
        };
      },
    };
    const lines = [];
    await readNdjson(body, (l) => void lines.push(l));
    expect(lines).toEqual(["héllo"]);
  });
});

describe("readChunk", () => {
  afterEach(() => resetBackendStopping());

  const failingWith = (error) => ({ read: () => Promise.reject(error) });

  it("marks a read that failed while the backend is stopping for good", async () => {
    markBackendStopping();
    const error = new TypeError("network error");
    await expect(readChunk(failingWith(error))).rejects.toBe(error);
    expect(isFromBackendStop(error)).toBe(true);
  });

  it("leaves a read that failed while the app runs, or that the caller aborted", async () => {
    const running = new TypeError("network error");
    await expect(readChunk(failingWith(running))).rejects.toBe(running);
    expect(isFromBackendStop(running)).toBe(false);

    markBackendStopping();
    const aborted = new DOMException("aborted", "AbortError");
    await expect(readChunk(failingWith(aborted))).rejects.toBe(aborted);
    expect(isFromBackendStop(aborted)).toBe(false);
  });

  it.each([undefined, null, "cut"])(
    "hands on a rejection that is no object: %s",
    async (reason) => {
      markBackendStopping();
      await expect(readChunk(failingWith(reason))).rejects.toBe(reason);
    }
  );
});
