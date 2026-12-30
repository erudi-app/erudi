// What the Providers card knows of a provider (#901) beside what the backend
// answers: where its users get a key, by the host of its address, and the
// words for a refusal.

import i18n from "../i18n";
import { apiErrorCode } from "./apiErrors";

// Data, not code: a service whose host is not here simply has no link.
const KEY_PAGES = {
  "api.openai.com": "https://platform.openai.com/api-keys",
  "api.anthropic.com": "https://platform.claude.com/settings/keys",
  "openrouter.ai": "https://openrouter.ai/settings/keys",
  "api.mistral.ai": "https://console.mistral.ai/api-keys",
  "api.groq.com": "https://console.groq.com/keys",
  "api.deepseek.com": "https://platform.deepseek.com/api_keys",
};

/** The page where a key of the service at `baseUrl` is created, or null. */
export function keyPageFor(baseUrl) {
  let host;
  try {
    host = new URL(baseUrl.trim()).hostname;
  } catch {
    // An address still being typed.
    return null;
  }
  return Object.hasOwn(KEY_PAGES, host) ? KEY_PAGES[host] : null;
}

/** The sentence for a reason the backend gave (`detail.reason`), or a plain one. */
export function reasonText(reason) {
  const key = `providers:reasons.${reason}`;
  return i18n.t(reason && i18n.exists(key) ? key : "providers:reasons.failed");
}

/** The sentence for a failed request of the card. */
export function failureText(error) {
  if (error?.reason) return reasonText(error.reason);
  const code = apiErrorCode(error?.data);
  if (code?.startsWith("SECRET_STORE")) return reasonText("secret_store");
  return error?.message ?? reasonText(null);
}
