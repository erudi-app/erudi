/**
 * Specs of a group of two launches (`"launches": 2` in groups.json): the
 * runner starts the group's app, runs its specs, quits the app, then starts
 * it again on the same data root and runs the specs a second time
 * (`ERUDI_E2E_LAUNCH`, read into `e2e.launch` and `e2e.launches`). A spec
 * declares each launch's tests with `onLaunch`, and hands the second launch
 * what it needs to find again (ids, contents) through files in the data root.
 */
import fs from "node:fs";
import path from "node:path";

const NAME = /^[a-z0-9]+(-[a-z0-9]+)*$/;

function fileOf(dataRoot, name) {
  if (!NAME.test(name)) {
    throw new Error(`relaunch name ${JSON.stringify(name)} must be lowercase words joined by '-'`);
  }
  return path.join(dataRoot, "e2e-relaunch", `${name}.json`);
}

/**
 * Keep `value` (JSON) for the second launch, under `name`.
 * @param {string} dataRoot - `e2e.dataRoot`.
 * @param {string} name
 * @param {object} value
 */
export function keepForRelaunch(dataRoot, name, value) {
  const file = fileOf(dataRoot, name);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, JSON.stringify(value, null, 2));
}

/**
 * What the first launch kept under `name`; throws when it kept nothing (its
 * tests failed or did not run).
 * @param {string} dataRoot
 * @param {string} name
 */
export function keptFromFirstLaunch(dataRoot, name) {
  const file = fileOf(dataRoot, name);
  let text;
  try {
    text = fs.readFileSync(file, "utf8");
  } catch {
    throw new Error(`the first launch kept no "${name}" (${file} is missing)`);
  }
  return JSON.parse(text);
}

/**
 * Declare `declare()`'s tests only on launch `number` of the group, so each
 * launch lists only its own tests.
 * @param {{launch: number, launches: number}} e2e - `readE2eEnvironment(process.env)`.
 * @param {number} number
 * @param {() => void} declare
 */
export function onLaunch(e2e, number, declare) {
  if (number > e2e.launches) {
    throw new Error(
      `a test of launch ${number} in a group of launches: ${e2e.launches} (groups.json)`
    );
  }
  if (e2e.launch === number) declare();
}
