/**
 * What the model is given now, read from the answer to `[MOCK:echo-history]`
 * (`echo_history` in tools/inference-mock/mock_server.py): the names of its
 * tools, and its system prompt. The rest of the echo is the conversation, which
 * may quote an earlier request: an echo is an answer like any other, and stays in
 * the history of the next one.
 */
export function offeredIn(echo) {
  const lines = echo.split("\n");
  const names = lines.find((line) => line.startsWith("tools: "))?.slice("tools: ".length);
  if (names === undefined) {
    throw new Error(`not an echo of the request: ${JSON.stringify(echo.slice(0, 200))}`);
  }
  return {
    tools: names === "none" ? [] : names.split(", "),
    system: lines.filter((line) => /^#\d+ system: /.test(line)).join("\n"),
  };
}
