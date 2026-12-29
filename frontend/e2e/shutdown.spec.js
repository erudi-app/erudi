/**
 * shutdown: a quit while an answer is being written leaves no error. On the
 * first launch this is the last test: the mock holds an answer and the runner
 * quits the app with it on screen. On the second launch the app log of that
 * quit holds no ERROR nor WARN line from the window. The file sorts after the
 * group's other specs, so nothing runs between its held turn and the quit.
 *
 * Only a quit that leaves the window up while the backend stops can be checked
 * (macOS: the runner asks the app to quit). Where the runner quits by closing
 * the window (Windows, Linux), the window is gone before the backend stops and
 * the check is skipped.
 */
import fs from "node:fs";
import { BackendLog } from "./helpers/backendLog";
import { startConversation } from "./helpers/conversation";
import { readE2eEnvironment } from "./helpers/environment";
import { waitForHold } from "./helpers/mockControl";
import { readQuit } from "./helpers/quitLog";
import { keepForRelaunch, keptFromFirstLaunch, onLaunch } from "./helpers/relaunch";
import { expect, test } from "./fixtures";

const KEPT = "shutdown";
const HELD = "Keep writing while I quit [MOCK:answer-hold=quit][MOCK:tokens=2]";
const launch = readE2eEnvironment(process.env);

onLaunch(launch, 1, () => {
  test("an answer is still being written when the app quits", async ({
    appPage,
    controlDir,
    e2e,
  }) => {
    const { model } = keptFromFirstLaunch(e2e.dataRoot, "persistence");
    await startConversation(appPage, model.id, HELD);
    await waitForHold(controlDir, "quit");
    await expect(
      appPage.locator('[data-testid="message"][data-sender="assistant"]').last()
    ).toHaveAttribute("data-streaming", "true");
    keepForRelaunch(e2e.dataRoot, KEPT, {
      appLogMark: fs.statSync(e2e.appLog).size,
      backendLogMark: new BackendLog(e2e.backendLog).mark(),
    });
  });
});

onLaunch(launch, 2, () => {
  test("the quit mid-answer left no error nor warning from the window", async ({ e2e }) => {
    const { appLogMark, backendLogMark } = keptFromFirstLaunch(e2e.dataRoot, KEPT);
    // A byte offset: sliced as bytes, then read as text.
    const quit = readQuit(fs.readFileSync(e2e.appLog).subarray(appLogMark).toString("utf8"));
    expect(quit.stopped, "the first launch's quit is in the app log").toBe(true);
    test.skip(
      quit.windowClosedFirst,
      "the quit closed the window first: it had nothing left to write"
    );
    // The quit did cut an answer, and the window lived to see it.
    expect(new BackendLog(e2e.backendLog).textSince(backendLogMark)).toMatch(
      /Interrupting 1 conversation turn/
    );
    expect(quit.linesAfterStop, "the window wrote during the stop").toBeGreaterThan(0);
    expect(quit.problems).toEqual([]);
  });
});
