import { describe, it, expect, beforeAll, afterAll } from "vitest";
import i18n from "../i18n";
import fr from "../locales/fr/downloads.json";
import { DOWNLOAD_ERROR_KEYS, downloadFailureMessage } from "./downloadErrors";

// Every code the backend stores on a failed download job (#780),
// DOWNLOAD_ERROR_CODES in backend/src/domains/llms/download_errors.py, and the
// sentence it must show, written out here rather than read from the table under
// test: a code mapped to another code's sentence fails its own row.
const SENTENCES = {
  offline: fr.errors.codes.offline,
  disk_full: fr.errors.codes.diskFull,
  gated: fr.errors.codes.gated,
  not_found: fr.errors.codes.notFound,
  rate_limited: fr.errors.codes.rateLimited,
  hub_unavailable: fr.errors.codes.hubUnavailable,
  interrupted: fr.errors.codes.interrupted,
  no_engine_artifact: fr.errors.codes.noEngineArtifact,
  raw_gguf_chunks: fr.errors.codes.rawGgufChunks,
  incomplete_split: fr.errors.codes.incompleteSplit,
  unsafe_file_name: fr.errors.codes.unsafeFileName,
  not_runnable: fr.errors.codes.notRunnable,
  integrity_failed: fr.errors.codes.integrityFailed,
  unexpected: fr.errors.failedUnexpectedly,
};

describe("downloadFailureMessage", () => {
  beforeAll(async () => {
    await i18n.changeLanguage("fr");
  });
  afterAll(async () => {
    await i18n.changeLanguage("en");
  });

  it("has a sentence for every code the backend stores", () => {
    expect(Object.keys(DOWNLOAD_ERROR_KEYS).sort()).toEqual(Object.keys(SENTENCES).sort());
  });

  it.each(Object.entries(SENTENCES))("says %s in the interface language", (code, sentence) => {
    expect(typeof sentence).toBe("string");
    expect(downloadFailureMessage(code)).toBe(sentence);
  });

  it("says the generic sentence for an unknown code and for a job without one", () => {
    expect(downloadFailureMessage("a_code_from_a_newer_backend")).toBe(
      fr.errors.failedUnexpectedly
    );
    expect(downloadFailureMessage(null)).toBe(fr.errors.failedUnexpectedly);
    expect(downloadFailureMessage(undefined)).toBe(fr.errors.failedUnexpectedly);
  });
});
