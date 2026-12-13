/**
 * Poll `read` until it answers something other than `undefined`/`null`, or
 * throw once `timeoutMs` has passed. An exception from `read` counts as "not
 * yet" and its message goes into the timeout error.
 * @template T
 * @param {() => T | Promise<T>} read
 * @param {{timeoutMs: number, intervalMs?: number, what: string}} options
 * @returns {Promise<T>}
 */
export async function pollUntil(read, { timeoutMs, intervalMs = 250, what }) {
  const deadline = Date.now() + timeoutMs;
  let last = "no attempt made";
  for (;;) {
    try {
      const value = await read();
      if (value !== undefined && value !== null) return value;
      last = "not yet";
    } catch (error) {
      last = error?.message || String(error);
    }
    if (Date.now() >= deadline) {
      throw new Error(`${what}: still waiting after ${timeoutMs} ms (${last})`);
    }
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
}
