import { useEffect, useRef } from "react";
import { useLocation } from "react-router-dom";
import { leaveArena } from "../shared/turns/arenaStore";
import { conversationIdFromPath, leaveConversation } from "../utils/ephemeralConversations";

/**
 * Deletes an ephemeral conversation when the user leaves it (#428): when the
 * conversation id in the route changes -- another conversation, the home page,
 * any other page -- and when the window closes or reloads (`pagehide`; on
 * macOS closing the window does not quit the app). Mounted once inside the
 * router, so leaving is read from the route itself and never from a page
 * unmounting (the conversation page stays mounted from one conversation to
 * the next). A re-render on the same route changes nothing; `leaveConversation`
 * is a no-op for a conversation that is not ephemeral or was already deleted.
 * The Arena's sides are ephemeral conversations too, kept as long as the
 * window: only its close or reload deletes them here.
 * A crash leaves it to the backend's next-start sweep. Renders nothing.
 */
export default function EphemeralConversationGuard() {
  const { pathname } = useLocation();
  const conversationId = conversationIdFromPath(pathname);
  const previousRef = useRef(conversationId);

  useEffect(() => {
    const previous = previousRef.current;
    previousRef.current = conversationId;
    if (previous !== null && previous !== conversationId) {
      leaveConversation(previous);
    }
  }, [conversationId]);

  useEffect(() => {
    const onPageHide = () => {
      if (previousRef.current !== null) {
        leaveConversation(previousRef.current, { keepalive: true });
      }
      leaveArena();
    };
    window.addEventListener("pagehide", onPageHide);
    return () => window.removeEventListener("pagehide", onPageHide);
  }, []);

  return null;
}
