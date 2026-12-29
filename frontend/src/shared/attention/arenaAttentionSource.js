// The Arena as a source of answers for the system notifications and the OS
// badges (attentionBridge.js describes a source). One key, "arena": the Arena
// is one page, and a comparison that ended out of sight marks it unseen as a
// whole. The notification is titled "Arena" and quotes the first panel's
// answer that finished; it opens the Arena page.
//
// `store` is the Arena store's surface:
//   subscribe(fn)  calls fn on any change; returns the unsubscribe function
//   getStatus()    "streaming", "queued", "done-unseen", "error-unseen", "idle"
//   isViewing()    whether the Arena page is shown
//   onEnded(fn)    calls fn({outcome: "answered"|"failed", queued, answers})
//                  for a comparison or a regenerated answer that ended on its
//                  own (never one the user stopped); `answers` is
//                  [{content, failed}] in the order the panels finished,
//                  `queued` what still waits in the Arena's queue.
import i18n from "../../i18n";
import { answerExcerpt } from "../../utils/answerExcerpt";
import { ARENA_PATH } from "../../utils/routes";

export const ARENA_KEY = "arena";

const UNSEEN_STATUSES = new Set(["done-unseen", "error-unseen"]);
const UNSEEN = Object.freeze([ARENA_KEY]);
const SEEN = Object.freeze([]);

export function createArenaAttentionSource({ store }) {
  return {
    source: "arena",
    subscribe: (listener) => store.subscribe(listener),
    unseenKeys: () => (UNSEEN_STATUSES.has(store.getStatus()) ? UNSEEN : SEEN),
    isDisplayed: (key) => key === ARENA_KEY && store.isViewing(),
    pathFor: () => ARENA_PATH,
    onAnswerEnded: (listener) =>
      store.onEnded((event) => {
        // The Arena's queue goes on: one notification when it drains.
        if (event.queued > 0) {
          return;
        }
        const first = (event.answers ?? []).find(
          (answer) => !answer.failed && answerExcerpt(answer.content)
        );
        listener({
          key: ARENA_KEY,
          title: i18n.t("main:attention.arenaTitle"),
          // A failure is announced as one, never with its error text; an
          // empty excerpt lets main write its generic line.
          excerpt:
            event.outcome === "answered" ? (first ? answerExcerpt(first.content) : "") : null,
          outcome: event.outcome,
        });
      }),
  };
}
