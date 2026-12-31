/* eslint-disable no-console */
// See the Electron documentation for details on how to use preload scripts:
// https://www.electronjs.org/docs/latest/tutorial/process-model#preload-scripts

const { contextBridge, ipcRenderer, webUtils } = require("electron");

// Vérifie si preload.js est bien chargé
console.log("Le script preload.js est chargé");

contextBridge.exposeInMainWorld("electron", {
  // Vérifie si l'API est exposée
  openDirectory: () => {
    return ipcRenderer.invoke("dialog:openDirectory");
  },
  getFilePath: (file) => {
    if (webUtils?.getPathForFile) {
      return webUtils.getPathForFile(file);
    }
    // Older Electron: the renderer-side property. Not logged here -- the
    // preload has no bridge to the log file, and the path lands in the
    // renderer's own records anyway.
    return file.path;
  },
});

// Local filesystem image loader (for reloading image attachments from stored
// paths). Answers {ok: true, dataUrl} or {ok: false, reason}: main refuses a
// file that is not an image or is over the size cap (utils/imageReader.js).
contextBridge.exposeInMainWorld("fsAPI", {
  readImageAsDataURL: (filePath) => ipcRenderer.invoke("fs:readImageAsDataURL", filePath),
});

// Pasted-image persistence: writes a clipboard image's bytes to disk and returns
// its absolute path, so a pasted attachment survives reload like a file one (#136).
contextBridge.exposeInMainWorld("imageAPI", {
  savePasted: (dataUrl) => ipcRenderer.invoke("image:savePasted", dataUrl),
});

// Markdown export of one conversation (#430). The renderer hands over a title
// and the text; the main process opens the save dialog and writes the file the
// user picks. The bridge takes no path and returns none: {status} only, one of
// "saved" | "cancelled" | "invalid" | "error".
contextBridge.exposeInMainWorld("exportAPI", {
  saveMarkdown: ({ title, text }) =>
    ipcRenderer.invoke("conversation:saveMarkdown", { title, text }),
});

// Backend lifecycle bridge: forwards run.py / main.js "backend-event" messages
// ({event: "starting"|"ready"|"shutdown"|"startup_error", code?, message?}) so the
// renderer can show a real error instead of an endless loading spinner.
contextBridge.exposeInMainWorld("backendAPI", {
  onBackendEvent: (callback) => {
    const handler = (_event, payload) => callback(payload);
    ipcRenderer.on("backend-event", handler);
    return () => ipcRenderer.removeListener("backend-event", handler);
  },
  // Recover {port, ready} if the renderer mounted after the events fired.
  getInfo: () => ipcRenderer.invoke("backend:getInfo"),
  // The launch's session token (#89): every request to the backend carries it
  // in X-Erudi-Session (config/api.js). Main answers the app window only, and
  // the window keeps it in memory (never in the URL nor in localStorage).
  getSessionToken: () => ipcRenderer.invoke("backend:getSessionToken"),
  // Actually re-spawn the backend (used by the error screen's Retry button).
  restartBackend: () => ipcRenderer.invoke("backend:restart"),
  // OS-correct path to the backend log, for the error screen.
  getLogPath: () => ipcRenderer.invoke("app:getLogPath"),
});

// Diagnostics bridge: what the Diagnostics page needs from the main process —
// the app's own version and platform, the last WARNING/ERROR records of the
// app log, and revealing a log file in the OS file manager. Read-only and
// local; the page sends nothing anywhere.
contextBridge.exposeInMainWorld("diagnosticsAPI", {
  getAppInfo: () => ipcRenderer.invoke("app:getInfo"),
  appLogTail: (limit) => ipcRenderer.invoke("diagnostics:appLogTail", limit),
  // Pass the backend log path to reveal that one; omit it for the app log.
  // Main refuses a path outside its known log directories.
  revealLog: (filePath) => ipcRenderer.invoke("logs:reveal", filePath),
});

// Where a conversation's shell works (#541): open it in the OS file manager.
// The window names the conversation, never a path; {opened, chosen}: `chosen`
// says the folder is the user's own (then not there when not opened).
contextBridge.exposeInMainWorld("workdirAPI", {
  open: (conversationId) => ipcRenderer.invoke("workdir:open", conversationId),
});

// The memories' folder (#578) in the OS file manager, the global one or a
// conversation's notes; whether it opened.
contextBridge.exposeInMainWorld("memoryAPI", {
  openFolder: (conversationId) => ipcRenderer.invoke("memory:openFolder", conversationId),
});

// The skills (#542): their folder in the OS file manager (whether it opened),
// and the zip file one is imported from (its path, or undefined).
contextBridge.exposeInMainWorld("skillsAPI", {
  openFolder: () => ipcRenderer.invoke("skills:openFolder"),
  pickZip: () => ipcRenderer.invoke("skills:pickZip"),
});

// Renderer log bridge: fire-and-forget forwarding of renderer logger entries
// ({ts, level, ns, msg, data}) to the main process, which persists them in the
// same log file QA already reads (see main.js "renderer-log" handler).
contextBridge.exposeInMainWorld("logAPI", {
  send: (entry) => ipcRenderer.send("renderer-log", entry),
});

// Interface language bridge (#385): the renderer owns the choice (i18next +
// the user_settings API) and tells main so the native menu and dialogs are
// rebuilt in the same language. Fire-and-forget, sent at boot and on change.
contextBridge.exposeInMainWorld("languageAPI", {
  set: (code) => ipcRenderer.send("language:set", code),
});

// System notifications and OS badges of answers that end out of sight
// (shared/attention in the renderer, utils/attentionNotifier.js in main). The
// renderer owns the turns, so it says what ended and what waits to be seen;
// main owns the window and the OS surfaces. A target is {source, key}, e.g.
// {source: "conversation", key: "7"}. Main keeps the target of a clicked
// notification and says {event: "open"}; the renderer takes the target
// (takePendingOpen) and opens that page, and takes it when its bridge mounts
// too, so a click during the loading screen is not lost.
contextBridge.exposeInMainWorld("attentionAPI", {
  // {target, title, excerpt, outcome: "answered" | "failed", displayed}.
  answerEnded: ({ target, title, excerpt, outcome, displayed }) =>
    ipcRenderer.send("attention:answer-ended", { target, title, excerpt, outcome, displayed }),
  // Every target whose answer waits to be seen: the OS badge counts them.
  setUnseen: (targets) => ipcRenderer.send("attention:set-unseen", targets),
  // The "System notifications" switch, sent at boot and on every change.
  setNotificationsEnabled: (enabled) => ipcRenderer.send("attention:set-enabled", enabled),
  // The target of the last click, once (null when there is none).
  takePendingOpen: () => ipcRenderer.invoke("attention:take-pending-open"),
  // A notification was clicked: callback() then takes the target. Removes
  // THIS listener only.
  onOpen: (callback) => {
    const handler = (_event, payload) => {
      if (payload?.event === "open") callback();
    };
    ipcRenderer.on("attention-event", handler);
    return () => ipcRenderer.removeListener("attention-event", handler);
  },
});

// Auto-updater bridge
contextBridge.exposeInMainWorld("updaterAPI", {
  // Register a callback for updater events from main process.
  // event types: "checking-for-update" | "update-available" | "update-not-available"
  //            | "download-progress" | "update-downloaded" | "download-cancelled"
  //            | "install-handed-off" | "error"
  //
  // The cleanup removes THIS listener only: the banner and the Settings card
  // both listen, and removing every listener would leave whichever unmounted
  // last the only one still hearing the updater.
  onUpdaterEvent: (callback) => {
    const handler = (_event, payload) => callback(payload);
    ipcRenderer.on("updater-event", handler);
    return () => ipcRenderer.removeListener("updater-event", handler);
  },
  // Trigger immediate quit-and-install
  installNow: () => ipcRenderer.invoke("updater:install-now"),
  // The manual flow behind the Settings card (#571): a check the user asked
  // for, then a download, whatever the automatic-updates preference says.
  // Both answer {ok} and never throw at the renderer.
  checkNow: () => ipcRenderer.invoke("updater:check-now"),
  downloadNow: () => ipcRenderer.invoke("updater:download-now"),
  // Recover the last phase/version if the card mounted after the events fired
  // -- the updater equivalent of "backend:getInfo".
  getState: () => ipcRenderer.invoke("updater:get-state"),
  // The renderer owns the three persisted update switches (the user_settings
  // API); main owns electron-updater and holds every check until this arrives.
  // The full snapshot {check, download, install}, null for a switch that could
  // not be read. Fire-and-forget, sent at boot and whenever the user changes one.
  setPreferences: (snapshot) => ipcRenderer.send("updater:set-preferences", snapshot),
  // The "Updated to X.Y.Z" dialog (#572): {running_version, last_seen_version,
  // notes} read from the user data folder, then recording the running version
  // as seen (main writes its own version, the renderer names none).
  getLaunchState: () => ipcRenderer.invoke("updater:get-launch-state"),
  markVersionSeen: () => ipcRenderer.invoke("updater:mark-version-seen"),
});
