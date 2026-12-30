/**
 * What the one download widget shows when several things have something to say
 * (a plain download, the updates of installed models). The rule, in order:
 *
 * 1. what stopped and waits for the user, the latest stop first, until it is
 *    dismissed or the user starts something else;
 * 2. what downloads, the first started first: one started meanwhile never
 *    takes its place;
 * 3. the last steps of an update, which need nothing from the user;
 * 4. what ended as asked, for a few seconds.
 *
 * The first one has the panel; each other has a line in it, and a click on the
 * line brings it to the front until something stops.
 */
const RANK = {
  failed: 0,
  stalled: 0,
  queued: 1,
  downloading: 1,
  finalizing: 1,
  updating: 2,
  completed: 3,
  cancelled: 3,
};

/** `items` (`{phase, stoppedAt}`, in the order they started) by the rule above. */
export function widgetOrder(items) {
  return [...items].sort(
    (a, b) => RANK[a.phase] - RANK[b.phase] || (b.stoppedAt ?? 0) - (a.stoppedAt ?? 0)
  );
}

/**
 * The bytes and the speed of a download, from its status reply: the backend's
 * ETA is remaining / rate, so rate = remaining / ETA. Null while unmeasured.
 */
export function transferReadouts({ phase, progress, totalBytes, timeLeft }) {
  const downloadedBytes = totalBytes > 0 ? (totalBytes * (progress ?? 0)) / 100 : null;
  const speedBytesPerSec =
    phase === "downloading" && totalBytes > 0 && timeLeft > 0
      ? (totalBytes - downloadedBytes) / timeLeft
      : null;
  return { downloadedBytes, speedBytesPerSec };
}
