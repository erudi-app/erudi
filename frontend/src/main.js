/* eslint-disable no-console */
const {
  app,
  BrowserWindow,
  ipcMain,
  dialog,
  Menu,
  nativeImage,
  Notification,
  session,
  shell,
} = require("electron");
const { createMainTranslator } = require("./i18n/mainTranslator");

// Interface language for the native menu and dialogs (#385). The renderer
// resolves the language (local mirror, OS locale, then the persisted user
// setting) and pushes it over IPC; main only mirrors it and rebuilds the menu.
const i18n = createMainTranslator("en");
const t = (key, vars) => i18n.t(key, vars);
const path = require("node:path");
const { spawn, execSync } = require("child_process");
const fs = require("fs");
const os = require("os");

// Pure, unit-tested startup helpers (shared with the renderer).
const { confirmBackendHealth } = require("./utils/backendHealth");
const { classifyStderrLine, withoutMountNotices } = require("./utils/backendStderr");
const { isWaitedOutStartupError } = require("./utils/backendRetry");
const {
  createBackendSupervisor,
  WAITING_PREVIOUS_SESSION_PHASE,
} = require("./utils/backendSupervisor");
const { buildBackendSpawnOptions, buildBackendEnv } = require("./utils/backendSpawn");
const {
  SESSION_TOKEN_ENV,
  appPageMatcher,
  createSessionTokenHandler,
  resolveSessionToken,
} = require("./utils/sessionToken");
const { SESSION_HEADER } = require("./config/api");
const { gracefulShutdown } = require("./utils/backendShutdown");
const { singleFlight } = require("./utils/singleFlight");
const { readAppLogTailResult } = require("./utils/appLogTail");
const {
  appLogSwitchAllowed,
  appLogVersionLines,
  switchAppLogForVersion,
} = require("./utils/appLogVersion");
const { describeProcessGone, errorText, formatMainRecord, stripAnsi } = require("./utils/mainLog");
const { createRendererConsoleForwarder, withoutFolders } = require("./utils/rendererConsole");
const { createBackendStartTracker, requestStop } = require("./utils/backendStartTracker");
const { configureUpdater, createUpdaterWiring } = require("./utils/updaterWiring");
const {
  DISABLE_AUTOUPDATE_ENV,
  createUpdaterLoader,
  isUpdaterSwitchedOff,
} = require("./utils/smokeBuild");
const { createElectronConversationSave, isAppWindowEvent } = require("./utils/conversationSave");
const { createAttentionNotifier } = require("./utils/attentionNotifier");
const { createOverlayDot } = require("./utils/overlayDot");
const {
  resolveDataLocations,
  listClearTargets,
  appLogSet,
  isConversationWorkdir,
  UPDATE_NOTES_FILE,
  LAST_SEEN_VERSION_FILE,
} = require("./utils/dataLocations");
const { createClearAllDataFlow, PENDING_CLEAR_FILE } = require("./utils/clearAllData");
const { createWorkdirOpener } = require("./utils/openWorkdir");
const { createMemoryFolderOpener, createSkillsFolderOpener } = require("./utils/openHomeFolder");
const { claimFolder, isOwnedFolder } = require("./utils/folderOwnership");
const {
  isClearAllDataAvailable,
  isInstanceRootRefused,
  createClearTargetGuard,
  isForeignFile,
  claimInstalledLogsFolder,
} = require("./utils/clearAllDataSetup");
const { setUpElectronPaths, openFirstWindow } = require("./utils/appStartup");
const { buildMenuTemplate } = require("./utils/applicationMenu");
const { readImageAsDataUrl } = require("./utils/imageReader");
const { savePastedImage } = require("./utils/pastedImage");
const { createAppLog } = require("./utils/appLog");

// The name the menus write. `app.name` is the package name ("erudi", lowercase),
// which also keys the userData folder and the single-instance lock: not for display.
const APP_DISPLAY_NAME = "Erudi";

// Where Erudi keeps what it stores: the backend's data and log folders, as
// backend/src/launcher/runtime_paths.py resolves them (utils/dataLocations.js
// computes the same folders, checked against one shared table). Open Data
// Folder, Clear All Data and the pasted images all go through it.
const dataLocations = resolveDataLocations({
  platform: process.platform,
  env: process.env,
  home: os.homedir(),
  tmpdir: os.tmpdir(),
  cwd: process.cwd(),
  isPackaged: app.isPackaged,
  devBackendRoot: path.resolve(app.getAppPath(), "..", "backend"),
});
// The backend this process spawns reads ERUDI_DATA_ROOT too: hand it the
// absolute folder resolved here, so a relative or ~ value cannot name another
// folder from the backend's own working directory.
if (dataLocations.instanceRoot) {
  process.env.ERUDI_DATA_ROOT = dataLocations.instanceRoot;
}
// The same for ERUDI_HOME_DIR, the agent's home when a run names it.
if (dataLocations.erudiHomeOverridden) {
  process.env.ERUDI_HOME_DIR = dataLocations.erudiHome;
}

// The local API's session token (#89, utils/sessionToken.js): minted once for
// this launch (a development run takes the developer's), kept in memory only.
// The backend gets it in its environment, the window over IPC, and every
// request main makes to the backend carries it. Removed from this process's own
// environment, so nothing else main starts inherits a developer's value.
const sessionToken = resolveSessionToken({ isPackaged: app.isPackaged, env: process.env });
delete process.env[SESSION_TOKEN_ENV];
const backendRequestHeaders = { [SESSION_HEADER]: sessionToken.token };

// electron-updater: only loaded in production to avoid dev noise. Reads
// latest.yml / latest-mac.yml from GitHub Releases and handles download +
// install of new versions. Loaded by setUpElectronPaths once an
// ERUDI_DATA_ROOT instance's Electron folders are set (utils/appStartup.js),
// before the single-instance lock is taken below.
// A load error is kept until the log file is set up below, then logged:
// electron-updater ships with every packaged build, so a require that fails
// is a packaging defect.
let updaterLoadError = null;
// A packaged smoke build (the end-to-end tests' build, utils/smokeBuild.js)
// started with ERUDI_DISABLE_AUTOUPDATE=1 never loads the updater; a release
// carries no marker, so the variable means nothing there. Logged below.
const updaterSwitchedOff = isUpdaterSwitchedOff({
  isPackaged: app.isPackaged,
  appPath: app.getAppPath(),
  readFile: fs.readFileSync,
  env: process.env,
});
// A claim that fails is logged once the log file exists (claimElectronFolders).
let electronClaimError = null;
const autoUpdater = setUpElectronPaths({
  app,
  electronDir: dataLocations.electronDir,
  claim: (dir) => {
    try {
      return claimFolder(dir, { namespaced: false });
    } catch (error) {
      electronClaimError = error;
      return false;
    }
  },
  loadUpdater: createUpdaterLoader({
    isPackaged: app.isPackaged,
    switchedOff: updaterSwitchedOff,
    load: () => {
      try {
        const updater = require("electron-updater").autoUpdater;
        updater.logger = require("electron-log");
        updater.logger.transports.file.level = "info";
        // Electron's logs folder (app.getPath("logs")) rather than the
        // library's own default: the same folder on a default install, and the
        // instance's under ERUDI_DATA_ROOT, where electron-log would still
        // write to ~/Library/Logs on macOS. Clear All Data deletes this folder.
        updater.logger.transports.file.resolvePathFn = (vars) =>
          path.join(vars.electronDefaultDir, vars.fileName);
        // Before anything can run: both library flags off (its defaults are
        // on) and its per-install identifier replaced by a constant.
        configureUpdater(updater);
        return updater;
      } catch (e) {
        updaterLoadError = e;
        return null;
      }
    },
  }),
});

// The update switches (#563) -- Check for updates, Download updates
// automatically, Install downloaded updates when I quit -- are persisted with
// the other user settings, which only the renderer can read, so main starts
// out not knowing them and does NOT check for updates until the renderer says
// so: checking early would send a request the user may have declined.
// Everything the updater does lives in utils/updaterWiring.js (tested against
// fakes of the library); this file only creates it and routes the IPC to it.
let updaterWiring = null;

// Renderer + preload entry resolution (replaces the @electron-forge/plugin-webpack
// magic globals). Prod (packaged): load the built files that sit next to this
// main bundle — .webpack/renderer/main_window/ — via file://. Dev: the
// webpack-dev-server serves the renderer at :3000 and writes preload.js to disk.
const MAIN_WINDOW_PRELOAD_WEBPACK_ENTRY = path.join(
  __dirname,
  "..",
  "renderer",
  "main_window",
  "preload.js"
);
const MAIN_WINDOW_RENDERER_INDEX = path.join(
  __dirname,
  "..",
  "renderer",
  "main_window",
  "index.html"
);
const RENDERER_DEV_URL = "http://localhost:3000/";

let backendProcess = null;
// Whether main asked a child to stop is recorded ON that child
// (requestStop, utils/backendStartTracker.js): a restart whose graceful
// shutdown times out spawns the replacement before the old child's exit
// event arrives, and a global flag reset at spawn would call that a crash.
let mainWindow = null;
let isCreatingWindow = false;
// The main window's console forwarder, told when its log bridge is heard from.
let windowConsole = null;
// Set once a quit-time graceful shutdown is in flight so before-quit runs its
// (async) teardown exactly once — the app.quit() it re-issues must fall through.
let shuttingDown = false;
// Backend readiness state, published to the renderer (covers the race where
// readiness happens before the renderer attaches its event listener — the
// renderer queries `backend:getInfo` on mount).
let resolvedPort = null;
let backendIsReady = false;

// Kill the backend process and its entire child tree.
// On Windows, SIGTERM only kills the parent — llama-server.exe is left orphaned.
// taskkill /F /T kills the full process tree.
function killBackend(proc) {
  if (!proc) {
    return;
  }
  if (process.platform === "win32") {
    try {
      execSync(`taskkill /F /T /PID ${proc.pid}`, { stdio: "ignore" });
    } catch (_) {
      // Process may have already exited
    }
  } else {
    try {
      // Kill the entire process group (negative PID) so uvicorn workers
      // and multiprocessing children are also terminated.
      process.kill(-proc.pid, "SIGTERM");
    } catch (_) {
      // Fallback if the process is no longer a group leader
      try {
        proc.kill("SIGTERM");
      } catch (_) {
        /* already exited */
      }
    }
  }
}

// Create a log file for debugging. This is THE file QA reads (app:getLogPath);
// renderer logs are forwarded here too via the "renderer-log" IPC channel. In
// Erudi's log folder, beside backend.log, or in the temporary folder when
// that folder cannot be written (utils/appLog.js).
// A folder of the instance that main creates before the backend does is marked
// as Erudi's here (the backend marks it only when it creates it itself).
function ensureInstanceFolder(dir) {
  if (dataLocations.instanceRoot) {
    claimFolder(dir, { namespaced: false });
  } else {
    fs.mkdirSync(dir, { recursive: true });
  }
}
const appLog = createAppLog({
  file: dataLocations.appLogFile,
  fallbackDir: os.tmpdir(),
  instanceRoot: dataLocations.instanceRoot,
});
const logFile = appLog.prepare();
// Its rotated copy, and the app version the log belongs to (#576).
const { old: oldLogFile, version: appLogVersionFile } = appLogSet(logFile);
const LOG_MAX_BYTES = 10 * 1024 * 1024; // 10 MB size cap
const LOG_STAT_EVERY = 200; // fs.stat is cheap but not free — sample it
let logWriteCount = 0;

// Size-cap rotation: stat the file on the first write and then every
// LOG_STAT_EVERY writes; past the cap, the current file replaces
// erudi-backend.old.log and a fresh one starts. Never throws.
const rotateLogIfNeeded = () => {
  logWriteCount += 1;
  if (logWriteCount % LOG_STAT_EVERY !== 1) return;
  try {
    const { size } = fs.statSync(logFile);
    if (size <= LOG_MAX_BYTES) return;
    fs.rmSync(oldLogFile, { force: true }); // rename() won't replace on Windows
    fs.renameSync(logFile, oldLogFile);
  } catch (_) {
    // Missing file or a losing race — never let rotation break logging.
  }
};

// Set by Clear All Data just before it deletes the app log: from then on this
// process writes to the console only, so no line brings the file back.
let appLogSilenced = false;

const log = (message) => {
  const timestamp = new Date().toISOString();
  const logMessage = `[${timestamp}] ${message}\n`;
  console.log(message);
  if (appLogSilenced) return;
  try {
    rotateLogIfNeeded();
    appLog.append(logMessage);
  } catch (err) {
    console.error("Failed to write to log file:", err);
  }
};

// Levelled records for main's own failures. `log()` writes unlevelled lines,
// which the Diagnostics panel skips on purpose (utils/appLogTail.js); these two
// state the level in the same shape the renderer bridge uses, so a backend that
// died or a renderer that crashed reaches the page that exists to report bugs.
const logWarn = (message, error) => log(formatMainRecord("WARN", message, error));
const logError = (message, error) => log(formatMainRecord("ERROR", message, error));

if (appLog.folderError) {
  logWarn(
    "Erudi's log folder cannot be written; the app log is in the temporary folder",
    appLog.folderError
  );
}

// The Electron folders Clear All Data may delete carry the ownership file
// (utils/clearAllDataSetup.js). Under ERUDI_DATA_ROOT, setUpElectronPaths
// marked them above, before Electron created them.
if (electronClaimError) {
  // Clear All Data then leaves these folders in place and names them.
  logWarn("Could not mark the Electron folders as Erudi's", electronClaimError);
}
{
  const error = claimInstalledLogsFolder({
    isPackaged: app.isPackaged,
    electronDir: dataLocations.electronDir,
    logsDir: app.getPath("logs"),
  });
  if (error) {
    // Same: the folder is then left in place and named.
    logWarn("Could not mark the Electron logs folder as Erudi's", error);
  }
}

// One Erudi at a time. A second launch would spawn a second backend on the
// same data folder while the first still runs (#706): it hands over to the
// running instance instead, which brings its window forward, and quits before
// it creates a window or spawns anything. The backend also refuses a data
// folder another backend holds (DATA_DIR_IN_USE), for the backend still
// finishing its exit after a quit. Packaged builds only: a dev run and the
// installed app share the lock's key (the app name), so `npm start` would
// otherwise quit while the installed app runs; dev does not spawn a backend.
const hasSingleInstanceLock = !app.isPackaged || app.requestSingleInstanceLock();
if (!hasSingleInstanceLock) {
  log("Another Erudi instance is running; handing over to it and quitting");
  app.quit();
}

// Windows shows a toast only for an app whose AppUserModelID matches a Start
// menu shortcut. The NSIS installer writes electron-builder's appId on the
// shortcuts it creates; Electron's default ID would not match, and the toasts
// would not show. The running window also groups with a taskbar pin made from
// those shortcuts. Packaged only: a run from source has no such shortcut.
const WINDOWS_APP_USER_MODEL_ID = "com.erudi.app";
if (process.platform === "win32" && app.isPackaged) {
  app.setAppUserModelId(WINDOWS_APP_USER_MODEL_ID);
}

// The app log belongs to the running app version (#576): at the first launch
// of another version the old file is moved aside before this launch writes
// anything else. After the single-instance lock, and in the packaged app
// only: a second instance and a dev run must never move the running app's log.
const appLogVersionSwitch = appLogSwitchAllowed({
  isPackaged: app.isPackaged,
  hasSingleInstanceLock,
})
  ? switchAppLogForVersion({
      fs,
      logFile,
      oldLogFile,
      versionFile: appLogVersionFile,
      version: app.getVersion(),
    })
  : null;
for (const line of appLogVersionLines(appLogVersionSwitch, app.getVersion())) log(line);
log(`Starting app, log file: ${logFile}`);
if (updaterLoadError) {
  logWarn("electron-updater could not be loaded; automatic updates are off", updaterLoadError);
}
if (updaterSwitchedOff) {
  log(`Automatic updates are off: smoke build started with ${DISABLE_AUTOUPDATE_ENV}=1`);
}
if (sessionToken.warning) logWarn(sessionToken.warning);

// ── What no catch sees ────────────────────────────────────────────────────────
// Each handler writes one ERROR record and changes nothing else about how the
// app behaves: `uncaughtExceptionMonitor` observes without replacing Electron's
// default handling of an uncaught exception (its dialog stays); an unhandled
// rejection in the main process is otherwise a warning on stderr after which
// the process goes on, and it still does; a process that is gone is gone.
process.on("uncaughtExceptionMonitor", (error, origin) => {
  logError(`Uncaught exception in the main process (${origin})`, error);
});
process.on("unhandledRejection", (reason) => {
  logError("Unhandled promise rejection in the main process", reason);
});
app.on("child-process-gone", (_event, details) => {
  logError(describeProcessGone(details?.type || "child", details));
});
app.on("render-process-gone", (_event, _contents, details) => {
  logError(describeProcessGone("renderer", details));
});

function resolvePackagedBackendPath() {
  // On Windows PyInstaller produces backend.exe; on macOS/Linux just backend
  const exeSuffix = process.platform === "win32" ? ".exe" : "";
  // Candidate locations inside the packaged app
  const candidates = [
    path.join(process.resourcesPath, "backend", `backend${exeSuffix}`),
    path.join(process.resourcesPath, "backend", "backend", `backend${exeSuffix}`),
    path.join(process.resourcesPath, "app.asar.unpacked", "backend", `backend${exeSuffix}`),
  ];

  log("Checking packaged backend paths...");
  log(`process.resourcesPath: ${process.resourcesPath}`);

  for (const c of candidates) {
    log(`Checking candidate: ${c}`);
    try {
      if (fs.existsSync(c)) {
        const stat = fs.statSync(c);
        log(`Found ${c}, isFile: ${stat.isFile()}, isExecutable: ${!!(stat.mode & 0o111)}`);
        if (stat.isFile()) {
          return c;
        }
      } else {
        log(`Path does not exist: ${c}`);
      }
    } catch (error) {
      logWarn(`Could not check the backend candidate ${c}`, error);
    }
  }
  return null;
}

const startRealBackend = () => {
  return new Promise((resolve, reject) => {
    log("Starting backend server...");

    // In development mode, assume backend is already running via dev-start.sh
    if (!app.isPackaged) {
      log("Development mode: assuming backend is running via dev-start.sh");
      // Just check if backend is responding
      const checkDevBackendHealth = async () => {
        const devPort = process.env.BACKEND_PORT || "27182";
        log(`Dev mode using port: ${devPort}`);

        // A cold or unclean pgserver start replays its WAL before the backend
        // can answer: ~26 s measured on Windows (#276), where each refused
        // fetch fails in milliseconds and the old 10 x 1 s window gave up in
        // ~10 s. A time-based deadline keeps the window honest whatever the
        // per-attempt cost (instant refusal or 2 s abort).
        const deadline = Date.now() + 90_000;
        for (let i = 0; Date.now() < deadline; i++) {
          try {
            log(`Dev backend health check attempt ${i + 1}`);
            const controller = new AbortController();
            const timeoutId = setTimeout(() => controller.abort(), 2000);

            const response = await fetch(`http://127.0.0.1:${devPort}/erudi/health/`, {
              signal: controller.signal,
              headers: backendRequestHeaders,
            });
            clearTimeout(timeoutId);

            if (response.ok) {
              const data = await response.json();
              log(`Backend is ready: ${data.message}`);
              resolve({ port: Number(devPort) });
              return;
            }
          } catch (error) {
            log(`Dev backend health check failed: ${error.message}`);
          }

          // Wait before next attempt
          await new Promise((r) => setTimeout(r, 1000));
        }

        // If we get here, backend is not responding
        logError(
          `Backend is not responding on localhost:${devPort}. Make sure to run: scripts/dev/dev-start.sh or set BACKEND_PORT env variable`
        );
        reject(new Error(`Backend is not responding on localhost:${devPort}`));
      };

      checkDevBackendHealth();
      return;
    }

    // Production mode: spawn packaged backend.
    // 27182 = Erudi's canonical port (digits of e, for erudites — see backend/run.py).
    const PORT = 27182;

    // The backend owns port selection: it scans 27182–27199 and announces the
    // resolved port back to us via its JSON lifecycle events (we forward it to the
    // renderer), so it's fine if this exact port is taken.
    let backendPath;
    if (app.isPackaged) {
      backendPath = resolvePackagedBackendPath();
    } else {
      const exeSuffix = process.platform === "win32" ? ".exe" : "";
      const devCandidates = [
        path.join(__dirname, "..", "..", "backend", "dist", "backend", `backend${exeSuffix}`),
        path.join(__dirname, "..", "..", "backend", "backend"),
      ];
      backendPath = devCandidates.find((p) => fs.existsSync(p)) || null;
    }

    if (!backendPath || !fs.existsSync(backendPath)) {
      const error =
        `Backend executable not found. Checked path: ${backendPath || "None"}\n` +
        "You likely need to build it first (e.g. 'pyinstaller backend.spec').";
      logError(error);
      reject(new Error(error));
      return;
    }

    log(`Spawning backend: ${backendPath} --port ${PORT}`);
    const workingDir = path.dirname(backendPath);
    log(`Working directory: ${workingDir}`);

    // Storage paths (embedded PostgreSQL data dir, model cache) are resolved
    // by the backend itself (src/launcher/runtime_paths.py) — nothing to pass.
    // buildBackendEnv inherits the parent environment, strips what must never
    // cross into the backend (the LangChain/LangSmith family, which would turn
    // on cloud tracing of every conversation), and adds PYTHONUTF8 and
    // ERUDI_WATCH_STDIN, ERUDI_APP_VERSION (backend.log belongs to the
    // running version, #576) and ERUDI_SESSION_TOKEN (the launch's session
    // token, #89: in the environment, never on the command line). See
    // utils/backendSpawn.js for the reasoning.
    const backendEnv = buildBackendEnv(process.env, {
      appVersion: app.getVersion(),
      sessionToken: sessionToken.token,
    });

    backendProcess = spawn(
      backendPath,
      ["--port", PORT.toString()],
      buildBackendSpawnOptions(process.platform, { cwd: workingDir, env: backendEnv })
    );

    log(`Backend process spawned with PID: ${backendProcess.pid}`);

    const proc = backendProcess;
    let actualPort = PORT;
    let capTimer = null;
    // The tracker is the single owner of the start-failure record: the first
    // cause to arrive (startup_error, spawn error, exit, safety cap) writes
    // the one ERROR and settles the promise; everything after it is a plain
    // line. reject carries the error CODE (string) so the supervisor can
    // classify it.
    const tracker = createBackendStartTracker({
      log,
      logError,
      // Waited out below (startBackendSupervised): not an ERROR per attempt.
      quietCodes: new Set(["DATA_DIR_IN_USE"]),
      onFail: (code, cause) => {
        if (capTimer) clearTimeout(capTimer);
        // The code drives the supervisor; the backend's own words go on the
        // error screen.
        reject(Object.assign(new Error(code), { detail: cause }));
      },
      onAbandon: () => {
        // Main stopped this child before it was ready (a Retry, a quit): no
        // failure to record, and no safety cap firing later.
        if (capTimer) clearTimeout(capTimer);
        reject(new Error("BACKEND_STOPPED"));
      },
      onSucceed: () => {
        if (capTimer) clearTimeout(capTimer);
        resolve({ port: actualPort });
      },
    });
    const succeed = tracker.succeed;
    const failWith = tracker.fail;

    // Absolute safety cap. The backend self-aborts at its own first-run-aware
    // budget (300s first run / 120s after) and emits startup_error, which we
    // catch below; this only fires if it goes completely silent. We NEVER kill
    // the backend just for being slow — that was the 30s-kill bug.
    const MAX_READY_WAIT_MS = 330000;
    capTimer = setTimeout(() => {
      failWith(
        "PORT_TIMEOUT",
        `did not report ready within the ${MAX_READY_WAIT_MS / 1000}s safety cap`
      );
    }, MAX_READY_WAIT_MS);

    backendProcess.stdout.on("data", (data) => {
      for (const line of data.toString().split(/\r?\n/)) {
        // The backend's console formatter colours its lines even on a pipe;
        // the app log is text read by people and parsers.
        const trimmed = stripAnsi(line).trim();
        if (!trimmed) continue;
        log(`Backend stdout: ${trimmed}`);
        let event = null;
        try {
          event = JSON.parse(trimmed);
        } catch (_) {
          continue; // ordinary (non-JSON) log line
        }
        if (!event || !event.event) continue;
        // Forward every structured event to the renderer (starting/phase/ready/…),
        // except a startup_error main is waiting out (DATA_DIR_IN_USE): the
        // supervisor sends a phase for it, and the error screen only if the
        // wait runs out.
        if (
          mainWindow &&
          !mainWindow.isDestroyed() &&
          // Only the packaged supervisor waits it out; without it (dev), the
          // error screen is the answer.
          !(app.isPackaged && isWaitedOutStartupError(event)) &&
          // Quitting: the window was told the backend is stopping, and a late
          // `ready` would take that back (App.jsx).
          !(shuttingDown && event.event === "ready")
        ) {
          mainWindow.webContents.send("backend-event", event);
        }
        if (event.event === "starting" && event.port) {
          actualPort = event.port;
          log(`Backend selected port: ${actualPort}`);
        } else if (event.event === "startup_error") {
          // The cause, with its traceback, is in backend.log (or on the
          // backend's stderr, echoed above); this is the parent's record.
          failWith(
            event.code || "BACKEND_STARTUP_FAILED",
            `backend reported startup_error${event.message ? `: ${event.message}` : ""}`
          );
        } else if (event.event === "ready") {
          if (event.port) actualPort = event.port;
          log(`Backend reported ready on port ${actualPort}; confirming health...`);
          confirmBackendHealth({
            fetchFn: (url) => fetch(url, { headers: backendRequestHeaders }),
            url: `http://127.0.0.1:${actualPort}/erudi/health/`,
          })
            .then((ok) => {
              if (ok) {
                log("Backend health confirmed.");
                succeed();
              } else {
                failWith(
                  "BACKEND_UNREACHABLE",
                  `reported ready on port ${actualPort} but health could not be confirmed`
                );
              }
            })
            .catch((error) => {
              failWith(
                "BACKEND_UNREACHABLE",
                `health check of port ${actualPort} threw: ${error.message}`,
                error
              );
            });
        }
      }
    });

    backendProcess.stderr.on("data", (data) => {
      const output = withoutMountNotices(stripAnsi(data.toString())).trim();
      if (!output) return;
      log(`Backend stderr: ${output}`);
      // stderr is advisory only. The backend emits authoritative startup_error
      // events on stdout; a stderr substring must never be treated as fatal — a
      // CPU build prints benign lines like "CUDA not available" / NVML / SQLAlchemy
      // "database" logs during a perfectly healthy boot. Log a hint at most.
      const hint = classifyStderrLine(output);
      if (hint) {
        // A missing Python module is a packaging defect; the GPU diagnostics
        // are the expected noise of a CPU build and stay unlevelled.
        const write = hint.code === "MISSING_DEPENDENCY" ? logError : log;
        write(`stderr hint: ${hint.code} - ${hint.message}`);
      }
    });

    backendProcess.on("exit", (code, signal) => {
      // The tracker decides the level: a stop main asked for, the crash that
      // is the start failure, a running backend that died, or the exit that
      // follows an already-recorded failure.
      tracker.exited(proc, code, signal);
      if (backendProcess === proc) backendProcess = null;
    });

    backendProcess.on("error", (error) => {
      failWith(
        "BACKEND_SPAWN_FAILED",
        `could not start the backend process ${backendPath}: ${error.message}`,
        error
      );
      if (mainWindow && !mainWindow.isDestroyed()) {
        mainWindow.webContents.send("backend-event", {
          event: "startup_error",
          code: "BACKEND_SPAWN_FAILED",
          message: error.message,
          source: "spawn",
        });
      }
    });
  });
};

// Supervise the backend's start: respawn transient failures, wait out a data
// folder the previous backend still holds, surface the rest. One loop at a
// time (utils/backendSupervisor.js): a Retry supersedes the running loop and
// a quit stands it down.
function sendBackendEvent(event) {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send("backend-event", event);
  }
}

// Main is about to stop the backend for good (a quit, Clear All Data): the
// window holds its conversations' queue (App.jsx), so nothing more is sent to
// a backend that is going, and the answer the backend ends as it stops is no
// answer that ended unseen (#817). A restart needs no word: the renderer asked
// for it and holds the queue itself.
function announceBackendStopping() {
  sendBackendEvent({ event: "backend_stopping" });
}

const backendSupervisor = createBackendSupervisor({
  startBackend: startRealBackend,
  stopBackend: () => {
    requestStop(backendProcess);
    killBackend(backendProcess);
    backendProcess = null;
  },
  sleep: (ms) => new Promise((r) => setTimeout(r, ms)),
  now: () => Date.now(),
  isQuitting: () => shuttingDown,
  log,
  logWarn,
  logError,
  onReady: (port) => {
    resolvedPort = port;
    backendIsReady = true;
    sendBackendEvent({ event: "backend_ready", port });
  },
  onWaiting: () => sendBackendEvent({ event: "phase", phase: WAITING_PREVIOUS_SESSION_PHASE }),
  onFailed: (code, error) =>
    sendBackendEvent({
      event: "startup_error",
      code,
      message: (error && error.detail) || code,
      source: "startup",
    }),
});

const startBackendSupervised = () => backendSupervisor.start();

// Create application menu with Help options
const createApplicationMenu = () => {
  const isMac = process.platform === "darwin";

  const template = buildMenuTemplate({
    t,
    isMac,
    appName: APP_DISPLAY_NAME,
    handlers: {
      openDataFolder,
      clearAllData: clearAllDataFromMenu,
      // Hidden in a run from source (clearAllDataAvailable).
      clearAllDataVisible: clearAllDataAvailable,
      learnMore: async () => {
        await shell
          .openExternal("https://github.com/erudi-app/erudi")
          .catch((error) => logWarn("Could not open the project page in the browser", error));
      },
    },
  });

  const menu = Menu.buildFromTemplate(template);
  Menu.setApplicationMenu(menu);
};

// ── Answers that end out of sight ─────────────────────────────────────────────
// The system notification, its click, and the OS badge (Dock count, Windows
// taskbar dot, Linux launcher count). The renderer says what ended and what
// waits to be seen (window.attentionAPI, preload.js); utils/attentionNotifier.js
// applies the quiet rule against this window and owns the OS surfaces.
let overlayDot = null;
const attention = createAttentionNotifier({
  Notification,
  app,
  getWindow: () => mainWindow,
  openWindow: () => {
    if (app.isReady()) createWindow();
  },
  platform: process.platform,
  t,
  appName: APP_DISPLAY_NAME,
  overlayIcon: () => {
    if (!overlayDot) overlayDot = createOverlayDot(nativeImage);
    return overlayDot;
  },
  logWarn,
});

// While the app quits (or clears its data), an answer the stopping backend
// ended is neither notified nor badged: the user is leaving (#817).
ipcMain.on("attention:answer-ended", (event, payload) => {
  if (shuttingDown) return;
  if (isAppWindowEvent(event, mainWindow)) attention.answerEnded(payload);
});

ipcMain.on("attention:set-unseen", (event, targets) => {
  if (shuttingDown) return;
  if (isAppWindowEvent(event, mainWindow)) attention.setUnseen(targets);
});

ipcMain.on("attention:set-enabled", (event, enabled) => {
  if (isAppWindowEvent(event, mainWindow)) attention.setEnabled(enabled);
});

ipcMain.handle("attention:take-pending-open", (event) =>
  isAppWindowEvent(event, mainWindow) ? attention.takePendingOpen() : null
);

const createWindow = async () => {
  if (isCreatingWindow || mainWindow) {
    log("Window creation already in progress or window exists, skipping...");
    return;
  }

  if (!app.isReady()) {
    log("createWindow called before app ready; deferring until ready event.");
    return;
  }

  isCreatingWindow = true;
  let win = null;
  try {
    log("Creating main window...");

    mainWindow = new BrowserWindow({
      width: 1280,
      height: 800,
      title: "erudi - BETA",
      webPreferences: {
        preload: MAIN_WINDOW_PRELOAD_WEBPACK_ENTRY,
        nodeIntegration: false,
        contextIsolation: true,
        enableRemoteModule: false,
        webSecurity: true,
      },
      autoHideMenuBar: true,
      // Personnalisation de la fenêtre - boutons à droite style Windows
      titleBarStyle: "default",
      frame: true,
    });
    win = mainWindow;

    // External links (window.open / target="_blank") must reach the system
    // browser instead of spawning a bare second Electron window.
    mainWindow.webContents.setWindowOpenHandler(({ url }) => {
      if (url.startsWith("https://") || url.startsWith("http://")) {
        shell.openExternal(url);
      }
      return { action: "deny" };
    });

    mainWindow.on("closed", () => {
      log("Main window closed");
      mainWindow = null;
      isCreatingWindow = false;
      attention.windowClosed();
    });

    // What the page shows is seen once the window has the focus again.
    mainWindow.on("focus", () => attention.windowFocused());

    // A hung renderer is the app not working, from the user's chair; both
    // transitions are recorded so the log says how long it lasted.
    mainWindow.webContents.on("unresponsive", () => {
      logError("The window's renderer is not responding");
    });
    mainWindow.webContents.on("responsive", () => {
      log("The window's renderer is responding again");
    });

    // A window that stays empty usually says why only in its console (a
    // bundle that fails to parse, a module that throws before the renderer's
    // own capture is installed) or in a preload that failed. A bundle that
    // is missing prints nothing there. utils/rendererConsole.js says which
    // console errors are recorded here and which their own writer already
    // records.
    const forwardConsole = createRendererConsoleForwarder(log);
    windowConsole = { webContents: mainWindow.webContents, forward: forwardConsole };
    mainWindow.webContents.on("console-message", forwardConsole);
    mainWindow.webContents.on("preload-error", (_event, preloadPath, error) => {
      // Without the preload the log bridge is missing: the logger's console
      // lines are then the only trace of what it records.
      forwardConsole.preloadFailed();
      // Its paths are reduced to file names: they name the user's home.
      logError(
        `The window's preload script failed: ${withoutFolders(String(preloadPath))}`,
        withoutFolders(errorText(error))
      );
    });

    mainWindow.webContents.on("dom-ready", () => {
      mainWindow.webContents
        .executeJavaScript(
          `
      // Block navigation everywhere, but let events bubble to React
      ['dragover','drop'].forEach(type =>
        window.addEventListener(type, e => e.preventDefault(), false)
      );
    `
        )
        .catch((error) => logWarn("Could not install the drop-navigation guard", error));
    });

    mainWindow.webContents.on("will-navigate", (event) => {
      event.preventDefault();
    });

    mainWindow.webContents.session.webRequest.onHeadersReceived((details, callback) => {
      // Skip header modification for backend API responses to preserve
      // chunked transfer-encoding and avoid buffering streaming responses.
      if (details.url.includes("/erudi/")) {
        callback({ cancel: false });
        return;
      }

      // `img-src` deliberately omits `https:`. The window has no use for remote
      // images (the logo is bundled, attachments are data: URLs), and allowing the
      // scheme would let a markdown image link written by a model, or carried by a
      // knowledge-base document, fetch a remote host and reveal the user's IP to
      // it. Keep the scheme out; public/index.html pins the same policy for the
      // packaged file:// document.
      callback({
        responseHeaders: {
          ...details.responseHeaders,
          "Content-Security-Policy": [
            "default-src 'self'; connect-src 'self' http://127.0.0.1:* http://localhost:*; script-src 'self' 'unsafe-inline' 'unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:;",
          ],
        },
      });
    });

    // The window only talks to loopback (the CSP's connect-src allows nothing
    // else), and Chromium holds a request until the system proxy configuration
    // (PAC/WPAD) is ready, loopback included: a slow one may delay the first
    // requests (#746). A direct connection does not wait for it. electron-updater
    // downloads through its own session (fromPartition("electron-updater")), so
    // updates keep the system proxy. A failure here never blocks the window.
    try {
      await win.webContents.session.setProxy({ mode: "direct" });
    } catch (error) {
      logWarn("Could not set the window session to a direct connection", error);
    }

    // The window may have been closed, and another created, while the setting
    // was applied: that one owns the flag and the load now.
    if (win.isDestroyed() || mainWindow !== win) return;

    if (app.isPackaged) {
      win.loadFile(MAIN_WINDOW_RENDERER_INDEX);
    } else {
      win.loadURL(RENDERER_DEV_URL);
    }

    if (process.env.NODE_ENV === "development") {
      win.webContents.openDevTools();
    }
  } finally {
    // Not when another window owns the flag by now (see the check above).
    if (!mainWindow || mainWindow === win) isCreatingWindow = false;
  }
};

// Chromium sandbox stays ON everywhere it can (#89): the switch below was a
// blanket workaround for the classic Electron sandbox launch failure on Linux
// (unprivileged user namespaces restricted on several distros, notably Ubuntu
// 24.04's AppArmor policy, which breaks AppImage startup). Keep it scoped to
// Linux only; macOS and Windows run fully sandboxed renderers.
if (process.platform === "linux") {
  app.commandLine.appendSwitch("no-sandbox");
}

// Backend readiness + diagnostics for the renderer. getInfo lets the renderer
// recover the resolved port / ready state if it mounted after the events fired
// (race-safe); restart actually re-spawns the backend (used by the Retry button).
ipcMain.handle("backend:getInfo", () => ({ port: resolvedPort, ready: backendIsReady }));
// The session token, to the app window's main frame only, and only while it
// shows the app's own page (preload.js, utils/sessionToken.js).
ipcMain.handle(
  "backend:getSessionToken",
  createSessionTokenHandler({
    token: sessionToken.token,
    isTrustedSender: (event) => isAppWindowEvent(event, mainWindow),
    isAppPage: appPageMatcher({
      isPackaged: app.isPackaged,
      indexPath: MAIN_WINDOW_RENDERER_INDEX,
      devUrl: RENDERER_DEV_URL,
    }),
  })
);
ipcMain.handle("app:getLogPath", () => logFile);

// ── Diagnostics ───────────────────────────────────────────────────────────────
// What the Diagnostics page needs from the main process. All of it is read
// locally and handed to the window; nothing is sent anywhere.

// The app's own identity. The backend has no version of its own, so the one
// electron-builder stamped into package.json is the app version, and it is
// still available when the backend never started -- which is the report we
// most want to receive.
ipcMain.handle("app:getInfo", () => ({
  version: app.getVersion(),
  platform: process.platform,
  arch: process.arch,
  electron: process.versions.electron,
  packaged: app.isPackaged,
  appLogPath: logFile,
}));

// Last WARNING/ERROR records of the app log, parsed by the same rules the
// backend applies to its own file (src/utils/appLogTail.js).
//
// Answers `{ok, records}`, never a bare list: a log that could not be read and
// a log with nothing in it are different facts, and the panel says "no warning
// or error recorded" for the second. Reporting the first as the second told
// the user all was well precisely when the app could not tell.
ipcMain.handle("diagnostics:appLogTail", (_event, limit) => {
  const count = Number.isInteger(limit) && limit > 0 && limit <= 500 ? limit : undefined;
  const result = readAppLogTailResult(logFile, count);
  if (!result.ok) {
    logWarn(`Could not read the app log tail for the Diagnostics panel: ${result.reason}`);
  }
  return result;
});

/**
 * Directories a log file is allowed to live in.
 *
 * `shell.showItemInFolder` takes whatever path it is given, and the path the
 * renderer passes comes from an HTTP response. Rather than trust it, the
 * handler checks the file sits in a directory this app writes logs to: the
 * backend's (utils/dataLocations.js, which mirrors
 * `backend/src/launcher/runtime_paths.py`) and the app log's, the same one
 * unless the log fell back to the temporary folder.
 */
function knownLogDirectories() {
  return [dataLocations.backendLogDir, path.dirname(logFile)].map((dir) => path.resolve(dir));
}

// Reveal a log file in the OS file manager. Called with the backend log path
// the backend reported, or with nothing, in which case the app log is used.
// A path outside a known log directory is refused and the app log is revealed
// instead -- never an arbitrary path.
ipcMain.handle("logs:reveal", (_event, filePath) => {
  let target = logFile;
  if (typeof filePath === "string" && filePath) {
    const resolved = path.resolve(filePath);
    if (knownLogDirectories().includes(path.dirname(resolved))) {
      target = resolved;
    } else {
      logWarn(`Refused to reveal a path outside the log directories: ${resolved}`);
    }
  }
  try {
    shell.showItemInFolder(target);
    return { success: true, path: target };
  } catch (error) {
    logError(`Failed to reveal the log file ${target}`, error);
    return { success: false, error: error.message };
  }
});

// "Open the folder" (#541): a conversation's work folder in the OS file
// manager: the folder the user chose, or its work folder in the agent's home.
// The window names the conversation; main reads the path from the backend
// (utils/openWorkdir.js).
const openWorkdir = createWorkdirOpener({
  readWorkdir: async (id) => {
    const answer = await fetch(
      `http://127.0.0.1:${resolvedPort}/erudi/conversations/${id}/workdir`,
      { headers: backendRequestHeaders }
    );
    if (!answer.ok) throw new Error(`HTTP ${answer.status}`);
    return answer.json();
  },
  isOwnWorkdir: (target) => isConversationWorkdir(target, dataLocations, { lstat: fs.lstatSync }),
  lstat: fs.lstatSync,
  shell,
  platform: process.platform,
  logWarn,
});
ipcMain.handle("workdir:open", (_event, conversationId) => openWorkdir(conversationId));

// "Open the folder" of the memories (#578): the global one, or a conversation's.
const openMemoryFolder = createMemoryFolderOpener({
  makeFolder: async (query) => {
    const answer = await fetch(`http://127.0.0.1:${resolvedPort}/erudi/memory/folder${query}`, {
      method: "POST",
      headers: backendRequestHeaders,
    });
    if (!answer.ok) throw new Error(`HTTP ${answer.status}`);
    return answer.json();
  },
  dataLocations,
  stat: fs.statSync,
  shell,
  logWarn,
});
ipcMain.handle("memory:openFolder", (_event, conversationId) => openMemoryFolder(conversationId));

// "Open the folder" of the skills (#542), and the zip one is imported from: the
// window sends the path it gets here to the backend, which reads the file.
const openSkillsFolder = createSkillsFolderOpener({
  ask: async () => {
    const answer = await fetch(`http://127.0.0.1:${resolvedPort}/erudi/skills/folder`, {
      method: "POST",
      headers: backendRequestHeaders,
    });
    if (!answer.ok) throw new Error(`HTTP ${answer.status}`);
    return answer.json();
  },
  dataLocations,
  stat: fs.statSync,
  shell,
  logWarn,
});
ipcMain.handle("skills:openFolder", () => openSkillsFolder());
ipcMain.handle("skills:pickZip", () =>
  pickPath({ properties: ["openFile"], filters: [{ name: "zip", extensions: ["zip", "skill"] }] })
);

// Renderer log bridge: the renderer forwards its logger calls here (fire-and-
// forget ipcRenderer.send, see preload.js logAPI) so they persist in the same
// file QA already reads. Entries are validated defensively — a malformed
// payload is dropped, never thrown on.
const RENDERER_LOG_MAX_CHARS = 4000;
const asLogString = (value, max) => (typeof value === "string" ? value.slice(0, max) : "");
ipcMain.on("renderer-log", (event, entry) => {
  try {
    // The bridge works: the logger's console lines are its again.
    if (windowConsole && event?.sender === windowConsole.webContents) {
      windowConsole.forward.bridgeReached();
    }
    if (!entry || typeof entry !== "object") return;
    const ns = asLogString(entry.ns, 120) || "unknown";
    const level = (asLogString(entry.level, 10) || "info").toUpperCase();
    const msg = asLogString(entry.msg, RENDERER_LOG_MAX_CHARS);
    const data = asLogString(entry.data, RENDERER_LOG_MAX_CHARS);
    log(`[renderer:${ns}] ${level} ${msg}${data ? ` ${data}` : ""}`);
  } catch (_) {
    // Logging must never crash the main process.
  }
});
// Single-flight: a restart requested while one is stopping the backend gets
// that restart's answer instead of spawning a second backend, which would
// fight the first over the embedded PostgreSQL data directory.
ipcMain.handle(
  "backend:restart",
  singleFlight(async () => {
    log("Renderer requested a backend restart.");
    // Graceful first (stop_postgres releases the data-dir locks) so the respawn
    // isn't racing an orphaned postmaster; killBackend is the hard fallback (#216).
    requestStop(backendProcess);
    await gracefulShutdown(backendProcess, { killFn: killBackend });
    backendProcess = null;
    backendIsReady = false;
    resolvedPort = null;
    startBackendSupervised();
    return { ok: true };
  })
);

// Export one conversation as Markdown (#430). The renderer sends its title and
// the text; main opens the save dialog itself and writes where the user chose.
// No path comes from the renderer, and only the main frame of the app window may ask.
ipcMain.handle(
  "conversation:saveMarkdown",
  createElectronConversationSave({
    dialog,
    fs,
    app,
    getWindow: () => mainWindow,
    t,
    logWarn,
    logError,
  })
);

// Renderer -> main: the interface language changed (or was resolved at boot).
ipcMain.on("language:set", (_event, code) => {
  if (i18n.setLanguage(code)) {
    log(`Interface language set to ${i18n.language}; rebuilding the application menu`);
    createApplicationMenu();
  }
});

// What the user picks in the system's dialog, or undefined.
async function pickPath(options) {
  // Attached to the window: it cannot be lost behind it.
  const result = mainWindow
    ? await dialog.showOpenDialog(mainWindow, options)
    : await dialog.showOpenDialog(options);
  return result.filePaths[0];
}
ipcMain.handle("dialog:openDirectory", () =>
  pickPath({ properties: ["openDirectory", "createDirectory"] })
);

// Read an image attachment back for the conversation thread. The path comes
// from a stored message, so utils/imageReader.js checks it first: an image
// extension on the real path, a regular file, at most MAX_IMAGE_BYTES.
// Answers {ok: true, dataUrl} or {ok: false, reason}; the thread says why a
// refused image is not shown.
ipcMain.handle("fs:readImageAsDataURL", async (_event, filePath) => {
  const result = await readImageAsDataUrl(filePath);
  if (result.ok) {
    return result;
  }
  // The conversation renders without this attachment: degraded, and the
  // path says which one (a file the user moved or deleted, usually).
  logWarn(`Could not read the image attachment ${filePath} (${result.reason})`, result.error);
  return { ok: false, reason: result.reason };
});

// Persist a pasted (clipboard) image in the data folder and return its path
// (utils/pastedImage.js): it then flows through the same [image_path:...]
// persistence and fs:readImageAsDataURL reload as any file attachment, and
// Clear All Data deletes it with the rest.
ipcMain.handle("image:savePasted", async (_event, dataUrl) => {
  try {
    ensureInstanceFolder(dataLocations.dataDir);
    const saved = savePastedImage(dataUrl, dataLocations.pastedImagesDir);
    if (!saved) {
      logWarn("Refused to save a pasted image that is not a supported raster format");
    }
    return saved;
  } catch (error) {
    // The pasted image is then kept as a bare placeholder and lost on reload.
    logError("Failed to save the pasted image to disk", error);
    return null;
  }
});

// ── Open Data Folder / Clear All Data (Help menu) ────────────────────────────

// The backend's data folder, created if this is a first run.
async function openDataFolder() {
  const dataDir = dataLocations.dataDir;
  try {
    ensureInstanceFolder(dataDir);
    // openPath answers an error message, or "" when the folder opened.
    const failure = await shell.openPath(dataDir);
    if (failure) {
      throw new Error(failure);
    }
    log(`Opened data folder: ${dataDir}`);
  } catch (error) {
    logError(`Failed to open the data folder ${dataDir}`, error);
    dialog.showErrorBox(
      t("dialogs.errorTitle"),
      t("dialogs.openDataFolderFailed", { error: error.message })
    );
  }
}

// What Clear All Data deletes (utils/dataLocations.js): the backend's data
// and log folders, the agent's home (~/.erudi), the pasted images an earlier version kept elsewhere, the
// Electron logs (electron-log writes nothing in a dev run without an
// instance root, and there that folder is the installed app's), Erudi's own
// files in the user data folder, and the app log, here and where released
// versions wrote it.
function clearTargets() {
  return listClearTargets(dataLocations, {
    userData: app.getPath("userData"),
    electronLogsDir: app.isPackaged || dataLocations.electronDir ? app.getPath("logs") : null,
    appLogFile: logFile,
  });
}

// The decisions about Clear All Data that are not the flow itself live in
// utils/clearAllDataSetup.js (tested): offered by the installed app only, an
// ERUDI_DATA_ROOT of the home folder or above refused, the guard of every
// deletion, and whether a file is another user's.
const clearAllDataAvailable = isClearAllDataAvailable({ isPackaged: app.isPackaged });
const instanceRootRefused = isInstanceRootRefused({
  instanceRoot: dataLocations.instanceRoot,
  platform: process.platform,
  home: os.homedir(),
});
const isSafeClearTarget = createClearTargetGuard({
  platform: process.platform,
  home: os.homedir(),
  instanceRoot: dataLocations.instanceRoot,
  userData: app.getPath("userData"),
});

// The interface's own storage (local storage, IndexedDB, caches...), cleared
// through Chromium rather than by deleting its profile folder under it.
async function clearInterfaceStorage() {
  await session.defaultSession.clearStorageData();
  await session.defaultSession.clearCache();
}

function clearResultDetail({ complete, leftInPlace, secretsLeft }) {
  const parts = [];
  if (secretsLeft) parts.push(t("dialogs.dataCleared.secretsLeft"));
  if (leftInPlace.length > 0) {
    parts.push(t("dialogs.dataCleared.leftInPlace", { folders: leftInPlace.join("\n") }));
  }
  parts.push(complete ? t("dialogs.dataCleared.detail") : t("dialogs.dataCleared.detailPending"));
  return parts.join("\n\n");
}

const SECRETS_DELETE_TIMEOUT_MS = 30_000;

const clearAllDataFlow = createClearAllDataFlow({
  context: { isPackaged: app.isPackaged, instanceRoot: dataLocations.instanceRoot },
  available: clearAllDataAvailable,
  rootRefused: instanceRootRefused,
  confirm: async () => {
    if (!mainWindow) {
      logWarn("Cannot clear data: no main window");
      return false;
    }
    const choice = await dialog.showMessageBox(mainWindow, {
      type: "warning",
      buttons: [t("dialogs.cancel"), t("dialogs.clearAll.confirm")],
      defaultId: 0,
      cancelId: 0,
      title: t("dialogs.clearAll.title"),
      message: t("dialogs.clearAll.message"),
      detail: t("dialogs.clearAll.detail"),
    });
    return choice.response === 1;
  },
  // The app quits at the end, whatever happens: the backend supervisor stands
  // down instead of respawning the backend stopped next, and the quit skips
  // the teardown already done here.
  markQuitting: () => {
    shuttingDown = true;
  },
  // The keys the user gave Erudi: the backend deletes them while it runs. The
  // system may ask the user to unlock its store, hence the long wait.
  deleteSecrets: async () => {
    if (!resolvedPort) throw new Error("no backend to ask");
    const answer = await fetch(`http://127.0.0.1:${resolvedPort}/erudi/secrets/`, {
      method: "DELETE",
      headers: backendRequestHeaders,
      signal: AbortSignal.timeout(SECRETS_DELETE_TIMEOUT_MS),
    });
    if (!answer.ok) throw new Error(`the backend answered ${answer.status}`);
  },
  // The same graceful stop a quit runs: the embedded Postgres and the backend
  // close their files; killBackend is the hard fallback (#216).
  stopBackend: async () => {
    if (!backendProcess) return;
    log("Stopping backend process...");
    announceBackendStopping();
    requestStop(backendProcess);
    await gracefulShutdown(backendProcess, { killFn: killBackend });
    backendProcess = null;
  },
  // A blank page writes nothing to the storage once it is cleared.
  quietRenderer: async () => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      await mainWindow.webContents.loadURL("about:blank");
    }
  },
  clearStorage: clearInterfaceStorage,
  silenceAppLog: () => {
    appLogSilenced = true;
  },
  targets: clearTargets,
  isSafe: isSafeClearTarget,
  isOwned: isOwnedFolder,
  isForeign: (target) => isForeignFile(target),
  markerPath: path.join(app.getPath("userData"), PENDING_CLEAR_FILE),
  showResult: async (result) => {
    await dialog.showMessageBox({
      type: "info",
      buttons: [t("dialogs.ok")],
      title: t("dialogs.dataCleared.title"),
      message: t("dialogs.dataCleared.message"),
      detail: clearResultDetail(result),
    });
  },
  showGaveUp: async (left) => {
    await dialog.showMessageBox({
      type: "warning",
      buttons: [t("dialogs.ok")],
      title: t("dialogs.clearAll.title"),
      message: t("dialogs.clearAll.gaveUp.message"),
      detail: t("dialogs.clearAll.gaveUp.detail", { files: left.join("\n") }),
    });
  },
  showRootRefused: async () => {
    dialog.showErrorBox(
      t("dialogs.errorTitle"),
      t("dialogs.clearAll.rootRefused", { root: dataLocations.instanceRoot })
    );
  },
  showError: async (error) => {
    dialog.showErrorBox(
      t("dialogs.errorTitle"),
      t("dialogs.clearAll.failedWithError", { error: error.message })
    );
  },
  quit: () => app.quit(),
  log,
  logWarn,
  logError,
});

const clearAllDataFromMenu = () => clearAllDataFlow.clearFromMenu();

// ── Auto-updater IPC ──────────────────────────────────────────────────────────
// The renderer side of utils/updaterWiring.js. Without an updater (running
// from source) every call answers "unavailable" and the cards say so.

// The last thing the updater said, so a window that mounts after the events
// fired is not blind -- the same contract as "backend:getInfo". The Settings
// card reads it to recover an update that was staged hours ago (#571).
//
// It lives in memory for the life of this process and is deliberately NOT
// persisted across restarts: after a relaunch the card starts at "idle" and
// the next check re-derives the truth -- the boot check when Check for
// updates is on, the button otherwise. A check does not look at
// electron-updater's download cache; the download that follows it does
// (automatic when Download updates automatically is on, the card's Download
// button otherwise), and serves the file from the cache without downloading
// anything again. A version string we wrote to disk cannot do that: it would
// still claim an update is staged after the cache was cleared, the release
// was pulled, or the app was updated by other means.
ipcMain.handle("updater:get-state", () =>
  updaterWiring
    ? updaterWiring.getState()
    : { available: false, phase: "idle", version: null, percent: 0, handedOff: false }
);

// Install now: quits, installs and relaunches.
ipcMain.handle("updater:install-now", () => {
  updaterWiring?.installNow();
});

// A check the user asked for, whatever Check for updates says.
ipcMain.handle("updater:check-now", () => {
  if (!updaterWiring) {
    return { ok: false, reason: "unavailable" };
  }
  return updaterWiring.checkNow();
});

// The second click: download the update that a check found.
ipcMain.handle("updater:download-now", () => {
  if (!updaterWiring) {
    return { ok: false, reason: "unavailable" };
  }
  return updaterWiring.downloadNow();
});

// Renderer -> main: the three persisted update switches, sent at boot and on
// every change ({check, download, install}, null for a switch the renderer
// could not read).
ipcMain.on("updater:set-preferences", (_event, snapshot) => {
  updaterWiring?.setPreferences(snapshot);
});

// ── "Updated to X.Y.Z" (#572) ─────────────────────────────────────────────────
// Two small files in the app's user data folder (UPDATE_NOTES_FILE and
// LAST_SEEN_VERSION_FILE, utils/dataLocations.js, which Clear All Data
// deletes): the release notes received with the last update downloaded, kept
// so the first launch of that version can show them offline, and the version
// the renderer's dialog last settled. The renderer decides whether to show
// the dialog (utils/updateNotice.js); main only reads and writes the files.

function userDataFile(name) {
  return path.join(app.getPath("userData"), name);
}

// A missing file is the normal case (no update downloaded yet, a fresh
// install), not a failure.
function readUserDataFile(name) {
  try {
    return fs.readFileSync(userDataFile(name), "utf8");
  } catch (err) {
    if (err.code !== "ENOENT") {
      logWarn(`Could not read ${name} in the user data folder`, err);
    }
    return null;
  }
}

// `releaseNotes` is what the feed carried: an HTML string, one entry per
// version, or nothing. It is stored as it came; the renderer turns it into
// text before showing it.
function keepReleaseNotes(info) {
  try {
    fs.writeFileSync(
      userDataFile(UPDATE_NOTES_FILE),
      JSON.stringify({ version: info.version, notes: info.releaseNotes ?? null })
    );
  } catch (err) {
    // The dialog then shows the version and the release page link instead.
    logWarn(`Updater: could not keep the release notes of v${info.version}`, err);
  }
}

ipcMain.handle("updater:get-launch-state", () => {
  const lastSeen = readUserDataFile(LAST_SEEN_VERSION_FILE)?.trim() || null;
  let notes = null;
  const rawNotes = readUserDataFile(UPDATE_NOTES_FILE);
  if (rawNotes !== null) {
    try {
      notes = JSON.parse(rawNotes);
    } catch (err) {
      logWarn("The kept release notes are not valid JSON; the dialog shows the link only", err);
    }
  }
  return { running_version: app.getVersion(), last_seen_version: lastSeen, notes };
});

// Records the version running now, never one the renderer names.
ipcMain.handle("updater:mark-version-seen", () => {
  try {
    fs.writeFileSync(userDataFile(LAST_SEEN_VERSION_FILE), app.getVersion());
    return { ok: true };
  } catch (err) {
    // The dialog comes back at the next launch; nothing else depends on it.
    logWarn("Could not record the running version as seen", err);
    return { ok: false };
  }
});

function sendUpdaterEvent(event, payload) {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send("updater-event", { event, ...payload });
  }
}

function setupAutoUpdater() {
  if (!autoUpdater) {
    return;
  }
  // No check yet: the wiring starts the first one once the renderer has
  // reported the user's switches.
  updaterWiring = createUpdaterWiring({
    updater: autoUpdater,
    nativeUpdater: process.platform === "darwin" ? require("electron").autoUpdater : null,
    platform: process.platform,
    send: sendUpdaterEvent,
    log,
    logWarn,
    onDownloaded: keepReleaseNotes,
  });
}

app
  .whenReady()
  .then(async () => {
    if (!hasSingleInstanceLock) return;
    log("App ready.");

    // Create application menu and window immediately — never block on backend startup.
    // The renderer handles the loading/error state via backend-event IPC messages.
    // Before the window and the backend: they would write again what a Clear
    // All Data left to delete (utils/appStartup.js).
    await openFirstWindow({
      // Then the log gets back what that clear took of this launch's.
      finishPendingClear: () =>
        clearAllDataFlow
          .finishPending()
          .finally(() =>
            appLog.settle(
              appLogVersionFile,
              appLogSwitchAllowed({ isPackaged: app.isPackaged, hasSingleInstanceLock })
                ? app.getVersion()
                : null
            )
          ),
      createApplicationMenu,
      createWindow,
      logError,
    });

    // Auto-updater: wire up events and kick off initial check (production only).
    setupAutoUpdater();

    if (!app.isPackaged) {
      // Dev mode: backend is expected to be already running via dev-start.sh.
      startRealBackend()
        .then(({ port }) => {
          resolvedPort = port;
          backendIsReady = true;
          if (mainWindow && !mainWindow.isDestroyed()) {
            mainWindow.webContents.send("backend-event", { event: "backend_ready", port });
          }
        })
        .catch((err) => log(`Dev backend not available: ${err.message}`));
      return;
    }

    // Production: supervise the backend in the background so the window stays
    // immediately usable (the renderer shows the loading/error state via events).
    startBackendSupervised();
  })
  .catch((error) => logError("Application start-up failed", error));

app.on("second-instance", () => {
  // Another launch was attempted: show the window that already exists (on
  // macOS it may have been closed with the app still in the dock).
  if (shuttingDown) {
    // The app is quitting, its window already hidden: showing it again would
    // put a closing window back on screen.
    log("Another launch was attempted while Erudi is quitting; nothing to show");
    return;
  }
  log("Another launch was attempted; focusing the existing window");
  if (mainWindow && !mainWindow.isDestroyed()) {
    if (mainWindow.isMinimized()) mainWindow.restore();
    mainWindow.show();
    mainWindow.focus();
  } else if (app.isReady()) {
    createWindow();
  }
});

app.on("activate", () => {
  if (BrowserWindow.getAllWindows().length === 0 && !mainWindow) {
    createWindow();
  }
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    // On non-macOS, closing all windows means quit. Let before-quit own the
    // backend teardown (graceful, then hard fallback) — just ask to quit.
    app.quit();
  }
  // On macOS: app stays alive in the dock after window close (standard convention).
  // Keep the backend running so re-clicking the dock icon reconnects instantly.
});

app.on("before-quit", (e) => {
  // Graceful backend shutdown before we actually quit: close stdin and let the
  // backend save the answers being written and run its lifespan (checkpointer
  // close, stop_postgres), else killBackend hard-kills the tree once the
  // shared budget is spent (#216, #817; utils/backendShutdown.js). Deferring
  // the quit once (via preventDefault) is the only way to await this; the
  // re-issued app.quit() finds shuttingDown=true and this handler falls through.
  // The window goes at once: the quit the user asked for never waits on screen.
  // Quitting is marked on every quit, child or not: the supervisor clears
  // the child during its respawn sleeps and must not respawn after a quit.
  if (shuttingDown) return;
  shuttingDown = true;
  if (backendProcess) {
    e.preventDefault();
    announceBackendStopping();
    if (mainWindow && !mainWindow.isDestroyed()) mainWindow.hide();
    log("Stopping backend process before quit...");
    requestStop(backendProcess);
    gracefulShutdown(backendProcess, { killFn: killBackend }).finally(() => {
      backendProcess = null;
      app.quit();
    });
  }
});
