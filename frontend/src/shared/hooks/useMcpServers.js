import { useCallback, useEffect, useRef, useState } from "react";
import apiClient from "../../services/api/client";
import { CONNECTING_POLL_MS, SETTLED_POLL_MS } from "../../utils/mcp";

const connecting = (lists) =>
  lists?.some((list) => list.servers.some((server) => server.state === "connecting"));

/**
 * The MCP servers at each of `paths` (one list per path: a conversation's, one
 * per panel in the Arena), read again while they are on screen: quickly while
 * one connects, slowly otherwise (a server comes and goes by itself). `run`
 * sends a change and shows the lists it answers with, if it answers some; a read
 * already on its way then is dropped, so it never undoes on screen what was just
 * done. It throws the API client's error, for the caller to say.
 */
export default function useMcpServers(paths) {
  const [lists, setLists] = useState(null);
  const [failed, setFailed] = useState(false);
  const changes = useRef(0);
  const key = paths.join(" ");

  useEffect(() => {
    let live = true;
    let timer;
    const read = async () => {
      const before = changes.current;
      let next = null;
      try {
        next = await Promise.all(key.split(" ").map((path) => apiClient.get(path)));
        if (!next.every((list) => Array.isArray(list?.servers))) throw new Error("not a list");
        if (live && before === changes.current) {
          setLists(next);
          setFailed(false);
        }
      } catch {
        // The API client recorded the failure; the screen says it, and the
        // next read may work.
        next = null;
        if (live) setFailed(true);
      }
      if (live) timer = setTimeout(read, connecting(next) ? CONNECTING_POLL_MS : SETTLED_POLL_MS);
    };
    read();
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [key]);

  const run = useCallback(async (request) => {
    changes.current += 1;
    const answer = await request();
    changes.current += 1;
    if (Array.isArray(answer)) setLists(answer);
    return answer;
  }, []);

  return { lists, failed, run };
}
