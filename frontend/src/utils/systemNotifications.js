/**
 * Hands the "System notifications" switch to the Electron main process.
 *
 * The switch lives in the user-settings singleton
 * (`system_notifications_enabled`), which only the renderer reads; main shows
 * the notifications (utils/attentionNotifier.js). The renderer sends the
 * persisted value at launch and every change the Settings page makes. Until a
 * value arrives, or when the settings cannot be read, main keeps its default:
 * on, the default of the setting. The badges never depend on it.
 */
import { createLogger } from "./logger";

const log = createLogger("systemNotifications");

/**
 * Reads the persisted switch and hands it to main.
 * @param {{get: Function}} client - API client (apiClient in the app).
 */
export async function syncSystemNotificationsWithMain(client) {
  try {
    const settings = await client.get("/user_settings/");
    const enabled = settings?.system_notifications_enabled;
    if (typeof enabled === "boolean") {
      notifySystemNotifications(enabled);
    }
  } catch (error) {
    log.warn("Could not read the System notifications setting; it stays on", error);
  }
}

/** Hands a value to main without reading it back (the Settings page's change). */
export function notifySystemNotifications(enabled) {
  window.attentionAPI?.setNotificationsEnabled?.(enabled);
}
