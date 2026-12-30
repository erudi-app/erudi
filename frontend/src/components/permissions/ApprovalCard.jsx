import React, { useId, useState } from "react";
import PropTypes from "prop-types";
import { ShieldQuestion } from "lucide-react";
import { useTranslation } from "react-i18next";
import { APPROVAL_ANSWERS, callText, explanationText, toolLabel } from "../../utils/permissions";

const secondaryButton =
  "rounded-lg border border-[var(--line-strong)] px-3.5 py-1.5 text-[13px] text-[var(--ink)] hover:bg-white/5 transition-colors disabled:cursor-not-allowed disabled:opacity-50";

// The refusal being written on each waiting card, by request. A card is made
// anew when its answer's stored row replaces the streamed one, a moment after
// it shows, and when the user comes back to the conversation: neither may
// close the field nor lose its words. Forgotten with the answer.
const refusalDrafts = new Map();

/** One call as it will run: its whole text in a mono block, then what it does. */
export function ApprovalCalls({ calls }) {
  return (
    <div className="flex flex-col gap-2">
      {calls.map((call, i) => (
        <div key={call.tool_call_id ?? i} className="flex flex-col gap-1.5">
          <pre
            data-testid="approval-card-call"
            className="whitespace-pre-wrap break-words rounded-lg bg-black/30 px-3 py-2 font-mono text-[12.5px] leading-relaxed text-[var(--ink)]"
          >
            {callText(call)}
          </pre>
          <p
            data-testid="approval-card-explanation"
            className="text-[12.5px] leading-relaxed text-[var(--ink-dim)]"
          >
            {explanationText(call)}
          </p>
        </div>
      ))}
    </div>
  );
}

ApprovalCalls.propTypes = {
  calls: PropTypes.arrayOf(PropTypes.object).isRequired,
};

/**
 * The card an answer paused on: "Allow this tool?" ("Allow this command?"
 * when any call is a command, `kind` "command"), every call of the batch
 * shown whole with its explanation, then the four answers — Refuse, Always
 * allow (a rule for every conversation), In this conversation (a rule for
 * this one), Allow once — and "Refuse and say why…", whose reason goes to the
 * model. One answer covers every call of the card. `disabled` while the
 * answer is on its way, or while the card is not this conversation's waiting
 * one yet (its answer still streaming). `failed` says the last answer could
 * not be sent.
 */
export default function ApprovalCard({ request, onDecide, disabled = false, failed = false }) {
  const { t } = useTranslation();
  const reasonId = useId();
  const [reason, setReason] = useState(() => refusalDrafts.get(request.approval_id) ?? null);
  const reasonOpen = reason !== null;
  const writeReason = (text) => {
    refusalDrafts.set(request.approval_id, text);
    setReason(text);
  };
  const calls = Array.isArray(request.calls) ? request.calls : [];
  const tools = [...new Set(calls.map((call) => toolLabel(call.tool_key ?? call.tool)))];
  const decide = (answer, withReason = null) => {
    if (disabled) return;
    refusalDrafts.delete(request.approval_id);
    onDecide(answer, withReason);
  };
  const trimmedReason = (reason ?? "").trim();
  // A call without a kind is a tool.
  const title = t(
    calls.some((call) => call.kind === "command")
      ? "permissions:card.titleCommand"
      : "permissions:card.titleTool"
  );

  return (
    <div
      data-testid="approval-card"
      data-approval-id={request.approval_id}
      role="group"
      aria-label={title}
      className="mb-2 mr-auto flex w-full max-w-[75%] flex-col gap-3 rounded-2xl border border-amber-400/30 bg-[var(--surface)] p-4"
    >
      <div className="flex flex-wrap items-baseline gap-x-2 gap-y-1">
        <ShieldQuestion className="h-4 w-4 shrink-0 self-center text-amber-300" aria-hidden />
        <span className="text-[15px] font-semibold text-[var(--ink)]">{title}</span>
        <span className="text-[13px] text-[var(--ink-faint)]">{tools.join(" · ")}</span>
      </div>
      <ApprovalCalls calls={calls} />
      {reasonOpen ? (
        <div className="flex flex-col gap-2">
          <label htmlFor={reasonId} className="text-[12px] text-[var(--ink-dim)]">
            {t("permissions:card.reasonLabel")}
          </label>
          <div className="flex items-start gap-2">
            <textarea
              id={reasonId}
              data-testid="approval-refuse-reason-input"
              rows={2}
              value={reason}
              autoFocus
              onFocus={(e) => e.target.setSelectionRange(reason.length, reason.length)}
              onChange={(e) => writeReason(e.target.value)}
              placeholder={t("permissions:card.reasonPlaceholder")}
              className="min-w-0 flex-1 resize-none rounded-lg border border-[var(--line-strong)] bg-black/20 px-3 py-2 text-[13px] text-[var(--ink)] placeholder-[var(--ink-faint)] focus:border-amber-300/60 focus:outline-none focus:ring-amber-300/60"
            />
            <button
              type="button"
              data-testid="approval-refuse-reason-submit"
              disabled={disabled || trimmedReason === ""}
              onClick={() => decide(APPROVAL_ANSWERS.REFUSE, trimmedReason)}
              className={secondaryButton}
            >
              {t("permissions:card.sendReason")}
            </button>
          </div>
        </div>
      ) : (
        <button
          type="button"
          data-testid="approval-refuse-reason-toggle"
          disabled={disabled}
          onClick={() => writeReason("")}
          className="w-fit text-[13px] text-[var(--ink-dim)] hover:text-[var(--ink)] disabled:opacity-50"
        >
          {t("permissions:card.refuseWithReason")}
        </button>
      )}
      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          data-testid="approval-refuse"
          disabled={disabled}
          onClick={() => decide(APPROVAL_ANSWERS.REFUSE)}
          className={secondaryButton}
        >
          {t("permissions:card.refuse")}
        </button>
        <button
          type="button"
          data-testid="approval-allow-always"
          disabled={disabled}
          onClick={() => decide(APPROVAL_ANSWERS.ALLOW_ALWAYS)}
          className={secondaryButton}
        >
          {t("permissions:card.allowAlways")}
        </button>
        <button
          type="button"
          data-testid="approval-allow-conversation"
          disabled={disabled}
          onClick={() => decide(APPROVAL_ANSWERS.ALLOW_CONVERSATION)}
          className={secondaryButton}
        >
          {t("permissions:card.allowConversation")}
        </button>
        <button
          type="button"
          data-testid="approval-allow-once"
          disabled={disabled}
          onClick={() => decide(APPROVAL_ANSWERS.ALLOW_ONCE)}
          className="rounded-lg bg-emerald-400 px-3.5 py-1.5 text-[13px] font-semibold text-[#0b2a22] hover:bg-emerald-300 transition-colors disabled:cursor-not-allowed disabled:opacity-50"
        >
          {t("permissions:card.allowOnce")}
        </button>
      </div>
      {failed && (
        <p role="alert" className="text-[12px] text-red-300/90">
          {t("permissions:card.failed")}
        </p>
      )}
    </div>
  );
}

ApprovalCard.propTypes = {
  request: PropTypes.shape({
    approval_id: PropTypes.string.isRequired,
    calls: PropTypes.arrayOf(PropTypes.object),
  }).isRequired,
  onDecide: PropTypes.func.isRequired,
  disabled: PropTypes.bool,
  failed: PropTypes.bool,
};
