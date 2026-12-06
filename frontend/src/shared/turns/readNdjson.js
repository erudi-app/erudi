// The NDJSON line splitter shared by the conversation turn store and the
// Arena (services/arenaService.js): the body is one JSON event per line
// (application/x-ndjson). A line can span chunks; a chunk can hold several
// lines. Lines are handed to `onLine` raw (parsing and trimming belong to the
// caller); a trailing line without its "\n" is handed over at the end of the
// stream (NDJSON ends every line with "\n", so this normally no-ops).
// `onLine` returning exactly `true` stops the read (the chat stream ends at
// its `done` event and ignores anything after it).
export async function readNdjson(body, onLine) {
  const reader = body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let streamDone = false;
  while (!streamDone) {
    const { done, value } = await reader.read();
    streamDone = done;
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    let newline;
    while ((newline = buffer.indexOf("\n")) !== -1) {
      const line = buffer.slice(0, newline);
      buffer = buffer.slice(newline + 1);
      if (onLine(line) === true) {
        return;
      }
    }
  }
  const rest = buffer + decoder.decode();
  if (rest.trim()) {
    onLine(rest);
  }
}
