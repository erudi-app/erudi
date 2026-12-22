import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";
import { describe, expect, it } from "vitest";
import { crc32, png, pngDataUrl, queryWithImage } from "./images";

describe("png", () => {
  it("is a PNG of the size asked, its chunks checked by their CRC", () => {
    const bytes = png(448, 336);
    expect(bytes.subarray(0, 8)).toEqual(Buffer.from("89504e470d0a1a0a", "hex"));
    expect(bytes.subarray(12, 16).toString("ascii")).toBe("IHDR");
    expect(bytes.readUInt32BE(16)).toBe(448);
    expect(bytes.readUInt32BE(20)).toBe(336);
    let at = 8;
    const types = [];
    while (at < bytes.length) {
      const length = bytes.readUInt32BE(at);
      const body = bytes.subarray(at + 4, at + 8 + length);
      expect(bytes.readUInt32BE(at + 8 + length)).toBe(crc32(body));
      types.push(body.subarray(0, 4).toString("ascii"));
      at += 12 + length;
    }
    expect(types).toEqual(["IHDR", "IDAT", "IEND"]);
  });

  it("holds one filtered row of RGB pixels per line", () => {
    const bytes = png(3, 2, [1, 2, 3]);
    const length = bytes.readUInt32BE(33);
    const raw = zlib.inflateSync(bytes.subarray(41, 41 + length));
    expect([...raw]).toEqual([0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 1, 2, 3]);
  });

  it("computes zlib's CRC-32", () => {
    expect(crc32(Buffer.from("IEND", "ascii"))).toBe(0xae426082);
  });
});

describe("queryWithImage", () => {
  it("writes the picked file and posts its data URL and its path", () => {
    const folder = fs.mkdtempSync(path.join(os.tmpdir(), "e2e-images-"));
    const bytes = png(2, 2);
    const body = queryWithImage(folder, "a.png", bytes, "what is it? [MOCK:tokens=2]");
    expect(body.question).toBe("what is it? [MOCK:tokens=2]");
    expect(body.images).toEqual([pngDataUrl(bytes)]);
    expect(body.image_paths).toEqual([path.join(folder, "a.png")]);
    expect(fs.readFileSync(body.image_paths[0])).toEqual(bytes);
    expect(body.client_turn_id).toMatch(/^[0-9a-f-]{36}$/);
  });
});
