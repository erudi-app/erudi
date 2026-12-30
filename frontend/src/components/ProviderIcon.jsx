import React from "react";
import PropTypes from "prop-types";
import { Cloud, Server } from "lucide-react";

/**
 * A cloud provider (#901): a cloud when its address is on the internet, a
 * server when it is on this computer or its network.
 */
export default function ProviderIcon({ reach, className = "h-4 w-4" }) {
  const Icon = reach === "internet" ? Cloud : Server;
  return <Icon aria-hidden data-reach={reach} className={`shrink-0 ${className}`} />;
}

export const REACH = PropTypes.oneOf(["computer", "network", "internet"]);

/** The provider of a cloud model, or null for a model of this computer. */
export const PROVIDER_SHAPE = PropTypes.shape({
  id: PropTypes.number,
  name: PropTypes.string.isRequired,
  protocol: PropTypes.string,
  reach: REACH.isRequired,
});

ProviderIcon.propTypes = { reach: REACH.isRequired, className: PropTypes.string };
