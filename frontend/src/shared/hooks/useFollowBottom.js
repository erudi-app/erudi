import { useCallback, useEffect, useRef, useState } from "react";

/**
 * A thread that follows its newest message until the user scrolls up:
 * `scrollRef` goes on the scrolling element, `items` is what it draws, and
 * `resetKey` (the conversation) starts over at the bottom. `follow()` makes
 * the view follow again (a message sent), `backToBottom()` goes there now,
 * and `scrolledUp` says whether the "back to the latest message" button shows.
 */
export default function useFollowBottom(resetKey, items) {
  const scrollRef = useRef(null);
  // A ref, not state: the scroll handler updates it on every scroll event, and
  // reading it from the auto-scroll effect must NOT re-run that effect. As state
  // it did (the effect depended on it), so toggling it near the bottom snapped
  // the view back down and the user could not scroll freely.
  const userScrolledUpRef = useRef(false);
  // The ref's state twin, for the "back to the latest message" button: set
  // only by the debounced position check, so it never flickers mid-scroll.
  const [scrolledUp, setScrolledUp] = useState(false);
  // Another conversation opens at its own bottom: it does not inherit the
  // scrolled-up state of the previous one.
  const [scrollSeenId, setScrollSeenId] = useState(resetKey);
  if (scrollSeenId !== resetKey) {
    setScrollSeenId(resetKey);
    setScrolledUp(false);
  }
  useEffect(() => {
    clearTimeout(scrollCheckTimerRef.current);
    userScrolledUpRef.current = false;
  }, [resetKey]);
  // The pending 100 ms re-check of the scroll position. Held in a ref so that
  // sending a message can cancel it: a re-check that fires after the send
  // would mark the view as scrolled up again.
  const scrollCheckTimerRef = useRef(null);

  // The user's return to the bottom (a message sent): a pending re-check of
  // the position must not undo it.
  const follow = useCallback(() => {
    clearTimeout(scrollCheckTimerRef.current);
    userScrolledUpRef.current = false;
    setScrolledUp(false);
  }, []);

  // Detect when user manually scrolls
  useEffect(() => {
    const scrollContainer = scrollRef.current;
    if (!scrollContainer) {
      return;
    }

    let lastScrollTop = scrollContainer.scrollTop;

    const handleScroll = () => {
      const currentScrollTop = scrollContainer.scrollTop;

      // If user scrolled up (not down), immediately stop auto-scrolling
      if (currentScrollTop < lastScrollTop) {
        userScrolledUpRef.current = true;
      }

      lastScrollTop = currentScrollTop;

      // Clear any pending timeout
      clearTimeout(scrollCheckTimerRef.current);

      // Wait a bit before checking position to avoid false positives during auto-scroll
      scrollCheckTimerRef.current = setTimeout(() => {
        const { scrollTop, scrollHeight, clientHeight } = scrollContainer;
        const isAtBottom = scrollHeight - scrollTop - clientHeight < 100; // Increased threshold to 100px

        // Only mark as scrolled up if user is significantly away from bottom
        userScrolledUpRef.current = !isAtBottom;
        setScrolledUp(!isAtBottom);
      }, 100); // Small delay to debounce
    };

    scrollContainer.addEventListener("scroll", handleScroll);
    return () => {
      clearTimeout(scrollCheckTimerRef.current);
      scrollContainer.removeEventListener("scroll", handleScroll);
    };
  }, []);

  // "Back to the latest message": go to the bottom and follow the answer again.
  const backToBottom = () => {
    follow();
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  };
  // Auto-scroll only when the user hasn't scrolled up. It follows the
  // rendered list — the store's tail changes on every flush — so coming back
  // to a streaming conversation lands at the bottom too.
  useEffect(() => {
    if (scrollRef.current && !userScrolledUpRef.current) {
      scrollRef.current.scrollTo({
        top: scrollRef.current.scrollHeight,
        behavior: "smooth",
      });
    }
  }, [items]);

  return { scrollRef, scrolledUp, follow, backToBottom };
}
