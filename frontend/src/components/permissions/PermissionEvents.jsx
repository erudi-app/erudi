import React, { useMemo, useState } from "react";
import PropTypes from "prop-types";
import { Check, ChevronDown, ChevronRight, CircleSlash, Lock, ShieldCheck } from "lucide-react";
import { useTranslation } from "react-i18next";
import ApprovalCard, { ApprovalCalls } from "./ApprovalCard";
import { permissionItemsOf } from "../../utils/traceEvents";
import { callSummary, decisionLine, requestSummary } from "../../utils/permissions";

const LINE_ICONS = { allowed: Check, refused: Lock, interrupted: CircleSlash };
const LINE_ICON_COLOURS = {
  allowed: "text-emerald-300",
  refused: "text-[var(--ink-dim)]",
  interrupted: "text-[var(--ink-faint)]",
};

/**
 * A request once answered (or interrupted), folded to one line kept in the
 * history: who decided, and the call's summary (cut on the line only). It
 * opens to show the calls whole again. A refusal with a reason says it under
 * the line. `decision` null: the request ended unanswered (Erudi closed while
 * it waited, or its turn was cut).
 */
export function ApprovalLine({ request, decision }) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const { tone, label } = decisionLine(decision);
  const Icon = LINE_ICONS[tone];
  const calls = Array.isArray(request.calls) ? request.calls : [];
  const reason = decision?.decision === "refused" ? decision.reason : null;
  return (
    <div
      data-testid="approval-line"
      data-private=""
      data-approval-id={request.approval_id}
      data-decision={tone}
      data-by={decision?.by ?? ""}
      data-scope={decision?.scope ?? ""}
      className="mb-2 mr-auto w-full max-w-[75%] rounded-xl border border-[var(--line-strong)] bg-white/[0.03] text-[var(--ink-dim)]"
    >
      <button
        type="button"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
        title={open ? t("permissions:line.hide") : t("permissions:line.show")}
        className="flex w-full items-center gap-2 px-3 py-1.5 text-left text-xs transition-colors hover:text-[var(--ink)]"
      >
        <Icon className={`h-3.5 w-3.5 shrink-0 ${LINE_ICON_COLOURS[tone]}`} aria-hidden />
        <span className="shrink-0 font-medium">{label}</span>
        <span className="min-w-0 flex-1 truncate text-[var(--ink-faint)]">
          · {requestSummary(calls)}
        </span>
        {open ? (
          <ChevronDown className="h-3.5 w-3.5 shrink-0" aria-hidden />
        ) : (
          <ChevronRight className="h-3.5 w-3.5 shrink-0" aria-hidden />
        )}
      </button>
      {reason && (
        <div data-testid="approval-line-reason" className="px-3 pb-2 pl-8 text-xs">
          {t("permissions:line.reason", { reason })}
        </div>
      )}
      {tone === "interrupted" && open && (
        <div className="px-3 pb-1 pl-8 text-xs italic text-[var(--ink-faint)]">
          {t("permissions:line.interruptedHint")}
        </div>
      )}
      {open && (
        <div className="px-3 pb-3 pl-8">
          <ApprovalCalls calls={calls} />
        </div>
      )}
    </div>
  );
}

ApprovalLine.propTypes = {
  request: PropTypes.shape({
    approval_id: PropTypes.string.isRequired,
    calls: PropTypes.arrayOf(PropTypes.object),
  }).isRequired,
  decision: PropTypes.shape({
    decision: PropTypes.string,
    by: PropTypes.string,
    scope: PropTypes.string,
    reason: PropTypes.string,
  }),
};

/** The discreet line of a tool call that ran, or was refused, without a card. */
export function ToolPermissionNote({ permission, event }) {
  const { t } = useTranslation();
  const Icon = permission === "refused_by_rule" ? Lock : ShieldCheck;
  const summary = callSummary({ tool: event.name, tool_key: event.name, args: event.args });
  return (
    <div
      data-testid="tool-permission-note"
      data-permission={permission}
      className="mb-1 mr-auto flex max-w-[75%] items-center gap-1.5 px-1 text-xs text-[var(--ink-faint)]"
    >
      <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden />
      <span className="shrink-0">{t(`permissions:notes.${permission}`)}</span>
      <span className="min-w-0 truncate">· {summary}</span>
    </div>
  );
}

ToolPermissionNote.propTypes = {
  permission: PropTypes.string.isRequired,
  event: PropTypes.shape({ name: PropTypes.string, args: PropTypes.object }).isRequired,
};

/**
 * What an answer's trace says about permissions, in its order: the notes of
 * calls that ran or were refused without a card, and each request for the
 * user's approval — the card while it waits, its folded line once answered.
 * A request is answerable only when it is the conversation's waiting one
 * (`pendingApprovalId`); while its answer is on its way (`decidingApprovalId`)
 * or its turn still streams it shows, disabled; any other unanswered request
 * was interrupted.
 */
export default function PermissionEvents({
  trace,
  pendingApprovalId = null,
  decidingApprovalId = null,
  streaming = false,
  failed = false,
  onDecide,
}) {
  const items = useMemo(() => permissionItemsOf(trace), [trace]);
  if (items.length === 0) {
    return null;
  }
  return (
    <div className="flex w-full flex-col">
      {items.map((item, i) => {
        if (item.kind === "note") {
          return <ToolPermissionNote key={i} permission={item.permission} event={item.event} />;
        }
        const { request, decision } = item;
        const id = request.approval_id;
        if (decision) {
          return <ApprovalLine key={id} request={request} decision={decision} />;
        }
        const waiting = id === pendingApprovalId;
        if (waiting || id === decidingApprovalId || streaming) {
          return (
            <ApprovalCard
              key={id}
              request={request}
              disabled={!waiting || id === decidingApprovalId}
              failed={waiting && failed}
              onDecide={(answer, reason) => onDecide?.(id, answer, reason)}
            />
          );
        }
        return <ApprovalLine key={id} request={request} decision={null} />;
      })}
    </div>
  );
}

PermissionEvents.propTypes = {
  trace: PropTypes.array,
  pendingApprovalId: PropTypes.string,
  decidingApprovalId: PropTypes.string,
  streaming: PropTypes.bool,
  failed: PropTypes.bool,
  onDecide: PropTypes.func,
};
