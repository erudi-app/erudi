/**
 * Images a spec sends: real PNG files of a chosen size, built here (the
 * backend decodes them to send the model its half-size copy, so they must be
 * valid), and the request a message with images is.
 */
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { randomUUID } from "node:crypto";

const CRC_TABLE = Array.from({ length: 256 }, (_, n) => {
  let c = n;
  for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});

/** The CRC-32 of `bytes` (PNG's, the same as zlib's). */
export function crc32(bytes) {
  let c = 0xffffffff;
  for (const byte of bytes) c = CRC_TABLE[(c ^ byte) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function chunk(type, data) {
  const length = Buffer.alloc(4);
  length.writeUInt32BE(data.length);
  const body = Buffer.concat([Buffer.from(type, "ascii"), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body));
  return Buffer.concat([length, body, crc]);
}

/**
 * A `width` x `height` RGB PNG of one colour (`rgb`, three bytes).
 * @returns {Buffer}
 */
export function png(width, height, rgb = [10, 120, 200]) {
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header[8] = 8; // bit depth
  header[9] = 2; // colour type: RGB
  const row = Buffer.alloc(1 + 3 * width);
  for (let x = 0; x < width; x += 1) row.set(rgb, 1 + 3 * x);
  const raw = Buffer.concat(Array.from({ length: height }, () => row));
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk("IHDR", header),
    chunk("IDAT", zlib.deflateSync(raw)),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

/** `bytes` as the data URL the window sends. */
export function pngDataUrl(bytes) {
  return `data:image/png;base64,${bytes.toString("base64")}`;
}

/**
 * Writes `bytes` under `folder` as `name` (a file the user picked, which the
 * window shows) and answers the body of a query that sends `question` with
 * it: the image's data URL and its path, as the window posts them.
 */
export function queryWithImage(folder, name, bytes, question) {
  fs.mkdirSync(folder, { recursive: true });
  const file = path.join(folder, name);
  fs.writeFileSync(file, bytes);
  return {
    question,
    images: [pngDataUrl(bytes)],
    image_paths: [file],
    client_turn_id: randomUUID(),
  };
}
