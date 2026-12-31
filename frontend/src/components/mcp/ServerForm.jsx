import React, { useId, useState } from "react";
import PropTypes from "prop-types";
import { Lock, Plug } from "lucide-react";
import { useTranslation } from "react-i18next";
import SegmentedControl from "../SegmentedControl";
import { mcpErrorText, parseVariables } from "../../utils/mcp";

const ONLINE = "online";
const LOCAL = "local";
const TEST_IDS = { [ONLINE]: "mcp-kind-online", [LOCAL]: "mcp-kind-local" };

// What a field looks like once filled: an address, a command, a variable. Not
// copy, the same in every language.
const EXAMPLES = {
  url: "https://mcp.linear.app/mcp",
  command: "uvx mcp-server-sqlite --db-path ~/data/sales.db",
  variables: "API_KEY=…",
};

const INPUT =
  "w-full rounded-lg border border-[var(--line-strong)] bg-[var(--canvas)] px-3 py-2 text-[13px] text-[var(--ink)] placeholder:text-[var(--ink-faint)] focus:outline-none focus:border-[var(--fit-good)] transition-colors";

function Labelled({ label, htmlFor, children }) {
  return (
    <div className="min-w-0 flex-1">
      <label htmlFor={htmlFor} className="mb-1.5 block text-[12px] text-[var(--ink-dim)]">
        {label}
      </label>
      {children}
    </div>
  );
}

Labelled.propTypes = {
  label: PropTypes.string.isRequired,
  htmlFor: PropTypes.string.isRequired,
  children: PropTypes.node.isRequired,
};

/**
 * The form of an MCP server (#543): a new one, online (an address and a key) or
 * local (a command and its variables), or the `server` to change, whose kind
 * stays. `onSave(fields)` sends what the form holds; what it refuses is said
 * under the fields. A key already stored is never shown: left empty it stays, and a
 * variable written without a value keeps the one it has, unless the address or the
 * command changes.
 * `secretsLocation` says where the keys go (`system` or `file`).
 */
export default function ServerForm({ server = null, secretsLocation, onSave, onCancel }) {
  const { t } = useTranslation();
  const [kind, setKind] = useState(server?.kind ?? ONLINE);
  const [name, setName] = useState(server?.name ?? "");
  const [url, setUrl] = useState(server?.url ?? "");
  const [key, setKey] = useState("");
  const [removeKey, setRemoveKey] = useState(false);
  const [command, setCommand] = useState(server?.command ?? "");
  const [variables, setVariables] = useState((server?.env_names ?? []).join("\n"));
  const [problem, setProblem] = useState(null);
  const [saving, setSaving] = useState(false);
  const id = useId();
  const local = kind === LOCAL;
  // Another address is another server, another command another program: the backend keeps
  // neither key, variable nor "always" for it. The hidden part of an address is not shown
  // in `server.url`, so it is left out of what is typed too.
  const moved =
    server !== null &&
    (local ? command.trim() !== server.command : url.trim().split(/[?#]/)[0] !== server.url);
  const hasKey = server?.has_key && !moved;
  const kept = moved ? [] : (server?.env_names ?? []);
  const complete = name.trim() !== "" && (local ? command : url).trim() !== "";

  const submit = async (event) => {
    event.preventDefault();
    if (!complete || saving) return;
    const fields = { name: name.trim() };
    if (server === null) fields.kind = kind;
    if (local) {
      const env = parseVariables(variables);
      const unknown =
        env &&
        Object.entries(env).find(([variable, value]) => value === null && !kept.includes(variable));
      if (env === null || unknown) {
        setProblem(t("mcp:errors.variables"));
        return;
      }
      fields.command = command.trim();
      fields.env = env;
    } else {
      fields.url = url.trim();
      if (key.trim()) fields.key = key.trim();
      else if (hasKey && removeKey) fields.key = "";
    }
    setProblem(null);
    setSaving(true);
    try {
      await onSave(fields);
    } catch (error) {
      // The API client recorded the failure; the form says it.
      setProblem(mcpErrorText(error));
      setSaving(false);
    }
  };

  return (
    <form
      data-testid="mcp-form"
      onSubmit={submit}
      className="flex flex-col gap-4 rounded-xl border border-[color-mix(in_srgb,var(--fit-good)_40%,transparent)] p-5"
    >
      <h3 className="text-[14px] font-medium text-[var(--ink)]">
        {t(server ? "mcp:form.editTitle" : "mcp:form.title")}
      </h3>
      {server === null && (
        <SegmentedControl
          label={t("mcp:form.kind")}
          value={kind}
          onChange={setKind}
          options={[
            { value: ONLINE, label: t("mcp:form.online"), testId: TEST_IDS[ONLINE] },
            { value: LOCAL, label: t("mcp:form.local"), testId: TEST_IDS[LOCAL] },
          ]}
        />
      )}
      <p className="text-[12px] leading-relaxed text-[var(--ink-faint)]">
        {t(local ? "mcp:form.localHint" : "mcp:form.onlineHint")}
      </p>
      <div className="flex flex-col gap-4 sm:flex-row">
        <Labelled label={t("mcp:form.name")} htmlFor={`${id}-name`}>
          <input
            id={`${id}-name`}
            data-testid="mcp-name"
            className={INPUT}
            value={name}
            maxLength={60}
            onChange={(event) => setName(event.target.value)}
          />
        </Labelled>
        {!local && (
          <Labelled label={t("mcp:form.address")} htmlFor={`${id}-url`}>
            <input
              id={`${id}-url`}
              data-testid="mcp-url"
              className={INPUT}
              value={url}
              placeholder={EXAMPLES.url}
              spellCheck={false}
              onChange={(event) => setUrl(event.target.value)}
            />
          </Labelled>
        )}
      </div>
      {local ? (
        <>
          <Labelled label={t("mcp:form.command")} htmlFor={`${id}-command`}>
            <input
              id={`${id}-command`}
              data-testid="mcp-command"
              className={`${INPUT} font-mono`}
              value={command}
              placeholder={EXAMPLES.command}
              spellCheck={false}
              onChange={(event) => setCommand(event.target.value)}
            />
          </Labelled>
          <Labelled label={t("mcp:form.variables")} htmlFor={`${id}-variables`}>
            <textarea
              id={`${id}-variables`}
              data-testid="mcp-variables"
              data-private=""
              className={`${INPUT} h-20 resize-y font-mono`}
              value={variables}
              placeholder={EXAMPLES.variables}
              spellCheck={false}
              onChange={(event) => setVariables(event.target.value)}
            />
            <p className="mt-1.5 text-[12px] text-[var(--ink-faint)]">
              {t(server && !moved ? "mcp:form.variablesKept" : "mcp:form.variablesHint")}
            </p>
          </Labelled>
        </>
      ) : (
        <div>
          <Labelled label={t("mcp:form.key")} htmlFor={`${id}-key`}>
            <input
              id={`${id}-key`}
              data-testid="mcp-key"
              data-private=""
              type="password"
              autoComplete="off"
              className={INPUT}
              value={key}
              placeholder={hasKey ? t("mcp:form.keyKept") : ""}
              onChange={(event) => setKey(event.target.value)}
            />
          </Labelled>
          {hasKey && (
            <label className="mt-2 flex items-center gap-2 text-[12px] text-[var(--ink-dim)]">
              <input
                type="checkbox"
                data-testid="mcp-remove-key"
                checked={removeKey && !key}
                disabled={key !== ""}
                onChange={(event) => setRemoveKey(event.target.checked)}
              />
              {t("mcp:form.removeKey")}
            </label>
          )}
        </div>
      )}
      {moved && (
        <p data-testid="mcp-moved" role="note" className="text-[12px] text-amber-100">
          {t(local ? "mcp:form.movedCommand" : "mcp:form.moved")}
        </p>
      )}
      {!local && (
        <p className="text-[12px] text-[var(--ink-faint)]">{t("mcp:form.keyInAddress")}</p>
      )}
      <p className="flex items-start gap-2 text-[12px] text-[var(--ink-faint)]">
        <Lock className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
        {t(secretsLocation === "file" ? "mcp:form.keptInFile" : "mcp:form.keptInSystem")}
      </p>
      {problem && (
        <p role="alert" className="text-[12px] text-red-300/90">
          {problem}
        </p>
      )}
      <div className="flex items-center justify-end gap-3">
        <button
          type="button"
          data-testid="mcp-cancel"
          onClick={onCancel}
          className="rounded-lg px-3 py-1.5 text-[13px] text-[var(--ink-dim)] hover:text-[var(--ink)] transition-colors"
        >
          {t("common:actions.cancel")}
        </button>
        <button
          type="submit"
          data-testid="mcp-save"
          disabled={!complete || saving}
          className="flex items-center gap-2 rounded-lg bg-[var(--fit-good)] px-3.5 py-1.5 text-[13px] font-medium text-[#0f2f25] transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-40"
        >
          <Plug className="h-4 w-4" aria-hidden />
          {t(server ? "mcp:form.save" : "mcp:form.connect")}
        </button>
      </div>
    </form>
  );
}

ServerForm.propTypes = {
  server: PropTypes.shape({
    kind: PropTypes.string.isRequired,
    name: PropTypes.string.isRequired,
    url: PropTypes.string,
    command: PropTypes.string,
    env_names: PropTypes.arrayOf(PropTypes.string).isRequired,
    has_key: PropTypes.bool.isRequired,
  }),
  secretsLocation: PropTypes.string,
  onSave: PropTypes.func.isRequired,
  onCancel: PropTypes.func.isRequired,
};
