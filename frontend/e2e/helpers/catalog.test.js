import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { catalogRow, signedCatalog, TEST_PUBLIC_KEY } from "./catalog";

const FIXTURE = path.resolve(__dirname, "../../../backend/tests/fixtures/e2e_catalog.json");

describe("signedCatalog", () => {
  it("signs with the key the backend's seam trusts", () => {
    const seam = path.resolve(__dirname, "../../../backend/src/seams/catalog.py");
    expect(fs.readFileSync(seam, "utf8")).toContain(`TEST_PUBLIC_KEY = "${TEST_PUBLIC_KEY}"`);
  });

  it("writes what the backend's verifier opens (test_catalog_refresh.py reads this fixture)", () => {
    const files = signedCatalog({
      sequence: 1790000060,
      rows: [catalogRow("Erudi E2E Model", "erudi-e2e/Published")],
    });
    // gzip's bytes depend on the zlib of the Node that runs: the fixture is
    // one run's output, and only its shape is compared here.
    const committed = JSON.parse(fs.readFileSync(FIXTURE, "utf8"));
    expect(Object.keys(files).sort()).toEqual(Object.keys(committed).sort());
    const manifest = (data) => JSON.parse(data.toString("utf8").split("\n")[1]);
    const mine = manifest(files["catalog-manifest.signed"]);
    const theirs = manifest(Buffer.from(committed["catalog-manifest.signed"], "base64"));
    expect(Object.keys(mine)).toEqual(Object.keys(theirs));
    expect(mine.generated_at).toBe(theirs.generated_at);
  });
});
