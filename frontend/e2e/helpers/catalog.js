/**
 * A model catalog published for the app of an end-to-end run
 * (docs/dev/catalog-publication.md): the signed manifest and its payload,
 * written where the Hugging Face mock serves the release `catalog`
 * (`<control dir>/catalog/`, `ERUDI_MOCK_CATALOG_URL`). Signed with the test
 * key only an armed seam trusts (`backend/src/seams/catalog.py`).
 */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";

const CONTEXT = "erudi-catalog-manifest-v1\n";
// An Ed25519 private key in PKCS #8 is this prefix, then its 32-byte seed.
const PKCS8_PREFIX = Buffer.from("302e020100300506032b657004220420", "hex");
const seed = crypto.createHash("sha256").update("erudi test catalog key").digest();
const testKey = crypto.createPrivateKey({
  key: Buffer.concat([PKCS8_PREFIX, seed]),
  format: "der",
  type: "pkcs8",
});

/** The test key's public half, as `TEST_PUBLIC_KEY` of the seam writes it. */
export const TEST_PUBLIC_KEY = crypto
  .createPublicKey(testKey)
  .export({ format: "der", type: "spki" })
  .subarray(-32)
  .toString("base64");

/** A base model's row. */
export function catalogRow(name, link) {
  return { name, link, type: "qwen", is_base: true, conversational: true, category: "general" };
}

/**
 * The release's two files, by name.
 * @param {{sequence: number, rows: object[]}} catalog - `sequence` is the Unix
 *   time it was built at; `rows` go to both engine formats.
 * @returns {Record<string, Buffer>}
 */
export function signedCatalog({ sequence, rows }) {
  const payload = zlib.gzipSync(JSON.stringify({ formats: { mlx: rows, gguf: rows } }));
  const name = `catalog-${sequence}.json.gz`;
  const manifest = JSON.stringify({
    schema: 1,
    sequence,
    generated_at: new Date(sequence * 1000).toISOString().replace(".000Z", "Z"),
    min_app_schema: 1,
    payload: name,
    sha256: crypto.createHash("sha256").update(payload).digest("hex"),
    size: payload.length,
  });
  const signature = crypto.sign(null, Buffer.from(CONTEXT + manifest), testKey);
  return {
    [name]: payload,
    "catalog-manifest.signed": Buffer.from(`ed25519 ${signature.toString("base64")}\n${manifest}`),
  };
}

/** Publish a catalog for the app that reads the mock of `controlDir`. */
export function publishCatalog(controlDir, catalog) {
  const folder = path.join(controlDir, "catalog");
  fs.mkdirSync(folder, { recursive: true });
  for (const [name, data] of Object.entries(signedCatalog(catalog))) {
    fs.writeFileSync(path.join(folder, name), data);
  }
}
