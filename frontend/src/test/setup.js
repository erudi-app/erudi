// Global vitest setup: initialize i18next synchronously in English so every
// component test renders the exact English copy the assertions expect, with
// no provider wiring per test. Tests that exercise other languages call
// `i18n.changeLanguage` themselves and reset in their own hooks.
import { afterEach } from "vitest";
import i18n from "../i18n";

if (i18n.language !== "en") {
  i18n.changeLanguage("en");
}

// A key the source language lacks renders as the raw key, in every language,
// and no assertion on other copy notices. i18next reports a key only when the
// lookup failed in every language of the fallback chain, so a hole that
// English fills (the parity check of locales.test.js) is not reported here.
const missingKeys = [];
i18n.options.saveMissing = true;
i18n.on("missingKey", (_languages, namespace, key) => {
  missingKeys.push(`${namespace}:${key}`);
});

afterEach(() => {
  const missing = missingKeys.splice(0);
  if (missing.length > 0) {
    throw new Error(
      `i18n key missing from the English catalog: ${[...new Set(missing)].join(", ")}`
    );
  }
});
