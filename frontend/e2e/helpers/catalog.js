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
import { HF_FIXTURES } from "./hfFixtures";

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

// One release of the Qwen main lineup, downloaded from a fixture repository.
// The base repository's name gives the family, the version and the size the
// Update rule compares (backend/src/database/catalog_facts.py); the dates keep
// it out of the models of the moment, the category out of the "general" domain.
const release = (name, link, base_repo, release_date) => ({
  ...catalogRow(name, link),
  param_size: 0.5,
  category: "code",
  catalog_facts: {
    base_repo,
    family: "Qwen",
    kind: "general",
    moe: false,
    multimodal: false,
    release_date,
  },
});

/**
 * Two releases of one lineup: an installed `older` is offered `newer`. Both
 * call tools and read no image, so the update applies; the newer one is the
 * slow fixture, whose download holds on `SLOW_HOLD_TOKEN`.
 */
export const RELEASES = {
  older: release(
    "Erudi E2E Older",
    HF_FIXTURES.mistral.link,
    "Qwen/Qwen3-0.6B",
    "2025-04-01T00:00:00+00:00"
  ),
  newer: release(
    "Erudi E2E Newer",
    HF_FIXTURES.slow.link,
    "Qwen/Qwen3.5-0.8B",
    "2025-08-01T00:00:00+00:00"
  ),
};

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
