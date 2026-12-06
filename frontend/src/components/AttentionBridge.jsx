import { useEffect, useRef } from "react";
import PropTypes from "prop-types";
import { useNavigate } from "react-router-dom";
import { connectAttention } from "../shared/attention/attentionBridge";
import { ATTENTION_SOURCES } from "../shared/attention/attentionSources";

/**
 * Mounted once inside the Router (App.jsx): connects every source of answers
 * to the main process, which shows the system notifications and the OS badge,
 * and opens the page a notification click asks for. Renders nothing.
 */
export default function AttentionBridge({ sources = ATTENTION_SOURCES }) {
  const navigate = useNavigate();
  // `navigate` changes with the location: the connection reads the current
  // one instead of reconnecting on every page change.
  const navigateRef = useRef(navigate);
  useEffect(() => {
    navigateRef.current = navigate;
  }, [navigate]);

  useEffect(
    () =>
      connectAttention({
        sources,
        api: window.attentionAPI,
        navigate: (path) => navigateRef.current(path),
      }),
    [sources]
  );

  return null;
}

AttentionBridge.propTypes = {
  sources: PropTypes.arrayOf(PropTypes.object),
};
