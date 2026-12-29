// The renderer half of the system notifications and the OS badges: every
// source of answers reports through this one bridge to the Electron main
// process (`window.attentionAPI`, preload.js), which owns the window state,
// the notifications and the badge (utils/attentionNotifier.js).
//
// A source is a store whose answers end out of sight:
//   source         its name, the `source` of every target it reports
//   subscribe(fn)  calls fn on any change; returns the unsubscribe function
//   unseenKeys()   the keys whose answer ended unseen (ready or failed)
//   onAnswerEnded(fn)  calls fn({key, title, excerpt, outcome}) for an answer
//                  that ended on its own (answered or failed, never stopped),
//                  or paused on a permission card ("approval")
//   isDisplayed(key)   whether the page shows that answer now
//   pathFor(key)   the route that opens it
// The conversations are one (conversationAttentionSource.js); the Arena is
// another, added to the list in attentionSources.js.
import { createLogger } from "../../utils/logger";

const defaultLog = createLogger("attention");

// The document is shown and has the focus: the user looks at the window.
const documentAttended = () =>
  typeof document !== "undefined" && !document.hidden && document.hasFocus();

/**
 * Connects the sources to main. Returns the disconnect function.
 *
 * @param {object} options
 * @param {object[]} options.sources
 * @param {object|undefined} options.api - window.attentionAPI
 * @param {(path: string) => void} options.navigate
 * @param {() => boolean} [options.isDocumentAttended]
 * @param {{warn: Function}} [options.log]
 */
export function connectAttention({
  sources,
  api,
  navigate,
  isDocumentAttended = documentAttended,
  log = defaultLog,
}) {
  if (!api) {
    // No Electron preload (a browser, an e2e context): no OS surface to drive.
    return () => {};
  }
  let connected = true;
  let lastUnseen = null;

  const pushUnseen = () => {
    const targets = sources.flatMap((source) =>
      source.unseenKeys().map((key) => ({ source: source.source, key: String(key) }))
    );
    const signature = JSON.stringify(targets);
    if (signature !== lastUnseen) {
      lastUnseen = signature;
      api.setUnseen(targets);
    }
  };

  const open = (target) => {
    const source = sources.find((candidate) => candidate.source === target?.source);
    if (source && typeof target.key === "string") {
      navigate(source.pathFor(target.key));
    }
  };

  const unsubscribers = sources.flatMap((source) => [
    source.subscribe(pushUnseen),
    source.onAnswerEnded(({ key, title, excerpt, outcome }) => {
      api.answerEnded({
        target: { source: source.source, key: String(key) },
        title,
        excerpt,
        outcome,
        displayed: source.isDisplayed(String(key)) && isDocumentAttended(),
      });
    }),
  ]);
  // Main keeps the target of a clicked notification until a page takes it:
  // at once when it says so, and at connect for a click made while no bridge
  // listened (the loading screen, a window opened by the click).
  const takePending = () =>
    Promise.resolve(api.takePendingOpen())
      .then((target) => {
        if (connected && target) {
          open(target);
        }
      })
      .catch((error) => {
        // The click is lost; the answer is still marked in the sidebar.
        log.warn("Could not read the answer a notification click asked for", error);
      });
  unsubscribers.push(api.onOpen(takePending));
  pushUnseen();
  takePending();

  return () => {
    connected = false;
    unsubscribers.forEach((unsubscribe) => unsubscribe?.());
  };
}
