/**
 * What the app log says about one quit: main's lines and the window's own
 * (`[renderer:<ns>] LEVEL message`), from a byte offset taken before the quit
 * up to the next launch's first line.
 */
const NEXT_LAUNCH = "Starting app, log file:";
const STOPPING = "Stopping backend process before quit";
const WINDOW_CLOSED = "Main window closed";
const RENDERER_PROBLEM = /\[renderer:[^\]]+\] (?:ERROR|WARN) /;

/**
 * @param {string} text - The app log from before the quit on.
 * @returns {{stopped: boolean, windowClosedFirst: boolean,
 *   linesAfterStop: number, problems: string[]}} `stopped`: main stopped the
 *   backend for the quit. `windowClosedFirst`: the window was gone by then
 *   (a quit by closing it), so it had nothing to write. `linesAfterStop`: the
 *   window's lines once main began the stop. `problems`: its ERROR and WARN
 *   lines of the whole stretch.
 */
export function readQuit(text) {
  const next = text.indexOf(NEXT_LAUNCH);
  const lines = (next < 0 ? text : text.slice(0, next)).split(/\r?\n/);
  const stop = lines.findIndex((line) => line.includes(STOPPING));
  const closed = lines.findIndex((line) => line.includes(WINDOW_CLOSED));
  return {
    stopped: stop >= 0,
    windowClosedFirst: closed >= 0 && (stop < 0 || closed < stop),
    linesAfterStop:
      stop < 0 ? 0 : lines.slice(stop + 1).filter((l) => l.includes("[renderer:")).length,
    problems: lines.filter((line) => RENDERER_PROBLEM.test(line)),
  };
}
