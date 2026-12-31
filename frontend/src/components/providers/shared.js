// What the parts of the Providers card (#901) share.
import PropTypes from "prop-types";

const BUTTON =
  "inline-flex shrink-0 items-center gap-2 whitespace-nowrap rounded-xl px-4 py-2 text-[13px] transition-colors " +
  "focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60 " +
  "disabled:cursor-not-allowed disabled:opacity-50";
export const PRIMARY_BUTTON = `${BUTTON} bg-[var(--fit-good)] font-medium text-[#0f2f25] enabled:hover:brightness-110`;
export const QUIET_BUTTON = `${BUTTON} text-[var(--ink-dim)] enabled:hover:text-[var(--ink)]`;
export const TEXT_FIELD =
  "w-full rounded-xl border border-[var(--line-strong)] bg-[var(--canvas)] px-3.5 py-2.5 text-[14px] " +
  "text-[var(--ink)] placeholder:text-[var(--ink-faint)] focus:outline-none " +
  "focus-visible:ring-2 focus-visible:ring-emerald-400/60 disabled:opacity-50";

/** A provider as `GET /providers/` answers it. */
export const PROVIDER = PropTypes.shape({
  id: PropTypes.number.isRequired,
  name: PropTypes.string.isRequired,
  protocol: PropTypes.string.isRequired,
  base_url: PropTypes.string.isRequired,
  reach: PropTypes.string.isRequired,
  has_key: PropTypes.bool.isRequired,
  key_hint: PropTypes.string,
  reachable: PropTypes.bool,
  models_listed: PropTypes.number.isRequired,
  models_shown: PropTypes.number.isRequired,
  conversations: PropTypes.number.isRequired,
});
