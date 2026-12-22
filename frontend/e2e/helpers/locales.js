/**
 * The interface's sentences from its locale files (`frontend/src/locales/
 * <lang>/<namespace>.json`). A first launch speaks the OS locale's language,
 * so a spec that asserts on a sentence reads it in the window's language
 * (`windowLanguage`) rather than hardcoding the English one.
 */
import fs from "node:fs";
import path from "node:path";

const LOCALES = path.join(__dirname, "..", "..", "src", "locales");

/**
 * The sentence of `key` (`namespace:dotted.path`) in `lang`, its `{{name}}`
 * placeholders filled from `values`. Throws on a language, a key or a
 * placeholder it cannot resolve.
 * @param {string} lang
 * @param {string} key
 * @param {object} [values]
 * @returns {string}
 */
export function localeText(lang, key, values = {}) {
  const [namespace, dotted] = key.split(":");
  const file = path.join(LOCALES, lang, `${namespace}.json`);
  if (!/^[a-z]{2}$/.test(lang) || !fs.existsSync(file)) {
    throw new Error(`no locale file for ${lang}:${namespace}`);
  }
  const text = dotted
    .split(".")
    .reduce((node, part) => node?.[part], JSON.parse(fs.readFileSync(file, "utf8")));
  if (typeof text !== "string") throw new Error(`no sentence for ${key} in ${lang}`);
  return text.replace(/\{\{\s*(\w+)\s*\}\}/g, (_, name) => {
    if (!(name in values)) throw new Error(`${key} needs a value for ${name}`);
    return String(values[name]);
  });
}

/** The language the window speaks (`<html lang>`, set by the renderer's i18n). */
export async function windowLanguage(page) {
  return page.evaluate(() => document.documentElement.lang);
}
