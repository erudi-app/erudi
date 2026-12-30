// The main-process half of "an answer ended out of sight": the system
// notification, what its click does, and the OS badge (the Dock count on
// macOS, a dot over the taskbar button on Windows, the launcher count where a
// Linux desktop supports one).
//
// The renderer owns the turns, so it says what ended (`answerEnded`) and which
// answers wait to be seen (`setUnseen`); main owns the window and the OS
// surfaces, so it applies the quiet rule against the real window state and
// shows, replaces, summarizes and withdraws the notifications. A target is
// `{source, key}`: `source` names the renderer store the answer belongs to
// ("conversation", and the Arena's), `key` the item in it (a conversation id).
// Main sends the target back on a click and never reads anything else from it.
//
// Everything Electron is injected, so the behaviour is tested against fakes
// (`attentionNotifier.test.js`); main.js wires the real objects.

/** Answers ending within this window are counted together for the summary. */
export const COALESCE_WINDOW_MS = 10_000;
/** From this many answers in one window, one summary replaces them. */
export const SUMMARY_MIN_ANSWERS = 3;
/** Groups Erudi's notifications (macOS thread, Windows toast group). */
export const NOTIFICATION_GROUP = "erudi-answers";
export const SUMMARY_NOTIFICATION_ID = "erudi-summary";

const TITLE_MAX_CHARS = 80;
const BODY_MAX_CHARS = 140;
// Short enough for a Windows toast tag (64 characters) once prefixed.
const SOURCE_PATTERN = /^[a-z][a-z-]{0,15}$/;
const KEY_PATTERN = /^[A-Za-z0-9_-]{1,40}$/;
// "approval": an answer paused on a permission card, waiting for the user.
const OUTCOMES = new Set(["answered", "failed", "approval"]);
const MAX_UNSEEN = 1000;

/** The OS identifier of a target's notification (toast tag, macOS identifier). */
export function notificationIdFor(targetId) {
  return `erudi-${targetId.replace(":", "-")}`;
}

function parseTarget(target) {
  if (!target || typeof target !== "object") {
    return null;
  }
  const { source, key } = target;
  if (typeof source !== "string" || !SOURCE_PATTERN.test(source)) {
    return null;
  }
  if (typeof key !== "string" || !KEY_PATTERN.test(key)) {
    return null;
  }
  return { source, key };
}

const targetIdOf = (target) => `${target.source}:${target.key}`;

// One line, no control characters, at most `max` characters (an ellipsis
// when cut).
function oneLine(value, max) {
  if (typeof value !== "string") {
    return "";
  }
  const text = value
    // eslint-disable-next-line no-control-regex -- the control characters are the point
    .replace(/[\u0000-\u001f\u007f]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  return text.length > max ? `${text.slice(0, max - 1).trimEnd()}…` : text;
}

/**
 * @param {object} deps
 * @param {Function} deps.Notification - Electron's Notification class
 * @param {{setBadgeCount: Function, focus: Function}} deps.app
 * @param {() => object|null} deps.getWindow - the app window, or null
 * @param {() => void} deps.openWindow - creates the window when there is none
 * @param {string} deps.platform - process.platform
 * @param {(key: string, vars?: object) => string} deps.t - main-process translator
 * @param {string} deps.appName - the display name, the title of last resort
 * @param {() => object} deps.overlayIcon - the Windows taskbar dot (NativeImage)
 * @param {(message: string) => void} deps.logWarn
 * @param {() => number} [deps.now]
 */
export function createAttentionNotifier(deps) {
  const { Notification, app, getWindow, platform, t, logWarn } = deps;
  const now = deps.now ?? (() => Date.now());

  let enabled = true;
  // The answers waiting to be seen, as the renderer last said (target ids).
  let unseen = new Set();
  // Target id -> { notification, target, withdrawOnFocus }. Every shown
  // notification stays referenced here until it is replaced, withdrawn or
  // clicked: one held by nothing can be collected, and its click is lost.
  const shown = new Map();
  // The summary on screen: { notification, updatedAt, answers }, `answers` a
  // Map of target id -> { outcome, withdrawOnFocus } holding the answers it
  // announced that are not seen yet.
  let summary = null;
  // The answers announced in the last COALESCE_WINDOW_MS and not seen since:
  // { id, at, outcome, withdrawOnFocus }.
  let recent = [];
  let lastBadgeCount = null;
  let failureLogged = false;
  // The target of the last click, until the page takes it: at once when its
  // attention bridge listens, or when the bridge mounts (a click during the
  // loading screen, or one that opened a new window).
  let pendingOpen = null;

  const liveWindow = () => {
    const win = getWindow();
    return win && !win.isDestroyed() ? win : null;
  };

  // The user is looking at the window: shown, not minimized, focused.
  const isAttended = (win) => !!win && win.isVisible() && !win.isMinimized() && win.isFocused();

  function show(options, target) {
    const notification = new Notification({ ...options, groupId: NOTIFICATION_GROUP });
    notification.on("click", () => open(target, notification));
    notification.on("failed", (_event, error) => {
      // Denied permission, an unsigned build, no notification server: the
      // badges still say it. Once per run, and never the title (user content).
      if (!failureLogged) {
        failureLogged = true;
        logWarn(`A system notification could not be shown: ${error}`);
      }
    });
    notification.show();
    return notification;
  }

  // Takes a notification off the screen and out of the notification center
  // (Windows removes it from the Action Center on close; macOS needs remove).
  function withdraw(notification, id) {
    notification.close();
    if (platform === "darwin" && typeof Notification.remove === "function") {
      Notification.remove(id);
    }
  }

  function withdrawTarget(targetId) {
    const entry = shown.get(targetId);
    if (entry) {
      shown.delete(targetId);
      withdraw(entry.notification, notificationIdFor(targetId));
    }
  }

  // The answer of `targetId` was seen: its notification goes, it leaves the
  // summary window and the summary, and a summary with nothing left goes.
  function seen(targetId) {
    withdrawTarget(targetId);
    recent = recent.filter((entry) => entry.id !== targetId);
    if (summary && summary.answers.delete(targetId) && summary.answers.size === 0) {
      withdraw(summary.notification, SUMMARY_NOTIFICATION_ID);
      summary = null;
    }
  }

  // One notification for a burst. It counts every answer it announces that
  // is not seen yet: the previous summary's and the window's. A failure is
  // never called ready: a burst with failures says how many failed.
  function showSummary(at, target) {
    const answers = new Map(summary ? summary.answers : []);
    recent.forEach(({ id, outcome, withdrawOnFocus }) => {
      withdrawTarget(id);
      answers.set(id, { outcome, withdrawOnFocus });
    });
    const count = answers.size;
    const failed = [...answers.values()].filter((answer) => answer.outcome === "failed").length;
    // Same identifier: the new summary replaces the old one in place.
    summary?.notification.close();
    summary = {
      answers,
      updatedAt: at,
      notification: show(
        {
          id: SUMMARY_NOTIFICATION_ID,
          title:
            failed === 0
              ? t("attention.summaryTitle", { count })
              : t("attention.summaryTitleWithFailures", { count }),
          body:
            failed === 0
              ? t("attention.summaryBody")
              : t("attention.summaryBodyWithFailures", { failed }),
        },
        target
      ),
    };
  }

  function open(target, notification) {
    // The OS takes a clicked notification away: forget it.
    for (const [id, entry] of shown) {
      if (entry.notification === notification) {
        shown.delete(id);
      }
    }
    if (summary?.notification === notification) {
      summary = null;
    }
    pendingOpen = target;
    const win = liveWindow();
    if (!win) {
      deps.openWindow();
      return;
    }
    if (win.isMinimized()) {
      win.restore();
    }
    win.show();
    win.focus();
    if (platform === "darwin") {
      // Bring the app in front of the one the user is in.
      app.focus({ steal: true });
    }
    // The page takes the target (takePendingOpen): a page whose bridge is not
    // mounted yet takes it when it mounts.
    win.webContents.send("attention-event", { event: "open" });
  }

  function updateBadge(count) {
    if (count === lastBadgeCount) {
      return;
    }
    if (platform === "win32") {
      // The overlay belongs to the window's taskbar button: no window, no
      // button; the next window gets the count from its page.
      const win = liveWindow();
      if (!win) {
        lastBadgeCount = null;
        return;
      }
      win.setOverlayIcon(
        count > 0 ? deps.overlayIcon() : null,
        count > 0 ? t("attention.overlayDescription", { count }) : ""
      );
    } else {
      // macOS Dock; Linux docks that read the LauncherEntry API (elsewhere
      // the call returns false and does nothing).
      app.setBadgeCount(count);
    }
    lastBadgeCount = count;
  }

  return {
    /**
     * An answer ended, or paused on a permission card. `payload`: `{target,
     * title, excerpt, outcome: "answered"|"failed"|"approval", displayed}`, `displayed` true when the renderer
     * shows that answer's page in a visible, focused document. Returns what
     * happened ("quiet", "disabled", "unsupported", "invalid", "shown",
     * "summarized").
     */
    answerEnded(payload) {
      const target = parseTarget(payload?.target);
      if (!target || !OUTCOMES.has(payload.outcome) || typeof payload.displayed !== "boolean") {
        logWarn("Ignoring a malformed answer-ended message from the window");
        return "invalid";
      }
      if (payload.displayed && isAttended(liveWindow())) {
        return "quiet";
      }
      if (!enabled) {
        return "disabled";
      }
      if (!Notification.isSupported()) {
        return "unsupported";
      }

      const id = targetIdOf(target);
      const at = now();
      // Ended on the page shown in an unfocused window: never unseen, so
      // seen the moment the window comes back.
      const withdrawOnFocus = !unseen.has(id);
      // A card waiting for the user is never summarized with answers: its
      // own notification says what waits, and where.
      if (payload.outcome === "approval") {
        shown.get(id)?.notification.close();
        shown.set(id, {
          target,
          withdrawOnFocus,
          notification: show(
            {
              id: notificationIdFor(id),
              title: oneLine(payload.title, TITLE_MAX_CHARS) || deps.appName,
              body: t("attention.approvalWaiting"),
            },
            target
          ),
        });
        return "shown";
      }
      recent = recent.filter((entry) => at - entry.at < COALESCE_WINDOW_MS && entry.id !== id);
      recent.push({ id, at, outcome: payload.outcome, withdrawOnFocus });

      // A burst, or an answer that follows a summary still on screen within
      // the window: the summary takes it.
      const summaryGoesOn = summary !== null && at - summary.updatedAt < COALESCE_WINDOW_MS;
      if (recent.length >= SUMMARY_MIN_ANSWERS || summaryGoesOn) {
        showSummary(at, target);
        return "summarized";
      }

      const body =
        payload.outcome === "failed"
          ? t("attention.answerFailed")
          : oneLine(payload.excerpt, BODY_MAX_CHARS) || t("attention.answerReady");
      // Same identifier: replaces the conversation's previous notification.
      shown.get(id)?.notification.close();
      shown.set(id, {
        target,
        withdrawOnFocus,
        notification: show(
          {
            id: notificationIdFor(id),
            title: oneLine(payload.title, TITLE_MAX_CHARS) || deps.appName,
            body,
          },
          target
        ),
      });
      return "shown";
    },

    /** The targets whose answer waits to be seen, every source together. */
    setUnseen(targets) {
      if (!Array.isArray(targets)) {
        logWarn("Ignoring a malformed unseen-answers message from the window");
        return;
      }
      const next = new Set(
        targets.slice(0, MAX_UNSEEN).map(parseTarget).filter(Boolean).map(targetIdOf)
      );
      const left = [...unseen].filter((id) => !next.has(id));
      unseen = next;
      left.forEach(seen);
      updateBadge(unseen.size);
    },

    /** The Settings switch. Badges ignore it. */
    setEnabled(value) {
      if (typeof value === "boolean") {
        enabled = value;
      }
    },

    /** The window came back: what its page shows is seen now. */
    windowFocused() {
      const shownOnPage = new Set();
      for (const [id, entry] of shown) {
        if (entry.withdrawOnFocus) shownOnPage.add(id);
      }
      for (const [id, answer] of summary ? summary.answers : []) {
        if (answer.withdrawOnFocus) shownOnPage.add(id);
      }
      recent.forEach((entry) => entry.withdrawOnFocus && shownOnPage.add(entry.id));
      shownOnPage.forEach(seen);
    },

    /**
     * The window closed (macOS keeps the app in the Dock): its page, and what
     * it knew was unseen, are gone. The notifications stay; a click opens a
     * new window on their answer.
     */
    windowClosed() {
      unseen = new Set();
      if (platform === "win32") {
        lastBadgeCount = null;
      } else {
        updateBadge(0);
      }
    },

    /** The target of the last click, once: the page opens it. */
    takePendingOpen() {
      const target = pendingOpen;
      pendingOpen = null;
      return target;
    },

    /** How many notifications are held (test seam: they must stay referenced). */
    liveNotificationCount() {
      return shown.size + (summary ? 1 : 0);
    },
  };
}
