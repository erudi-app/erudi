import React, { useId, useRef, useState } from "react";
import PropTypes from "prop-types";
import { Check, Eye, EyeOff, Lock, Plug } from "lucide-react";
import { useTranslation } from "react-i18next";
import apiClient from "../../services/api/client";
import { failureText, keyPageFor, reasonText } from "../../utils/providers";
import { PRIMARY_BUTTON, PROVIDER, QUIET_BUTTON, TEXT_FIELD } from "./shared";
import SegmentedControl from "../SegmentedControl";

const PROTOCOLS = ["openai", "anthropic"];
const ADDRESS_LIKE = {
  openai: "https://api.example.com/v1",
  anthropic: "https://api.example.com",
};

/**
 * Adding a cloud provider, or changing `provider` (#901): its type of API
 * (fixed once added), its name, its address and its key. "Test the connection"
 * tries what is typed and saves nothing; `onSaved` gets the provider as saved.
 *
 * The key only ever goes to the backend: it is never read back, so the field of
 * a provider that has one is empty, and leaving it empty keeps it. The backend
 * asks for it again when the address leads to another server.
 */
export default function ProviderForm({ provider = null, keyLocation, onSaved, onCancel }) {
  const { t } = useTranslation();
  const id = useId();
  const [protocol, setProtocol] = useState(provider?.protocol ?? "openai");
  const [name, setName] = useState(provider?.name ?? "");
  const [baseUrl, setBaseUrl] = useState(provider?.base_url ?? "");
  const [key, setKey] = useState("");
  const [removeKey, setRemoveKey] = useState(false);
  const [keyShown, setKeyShown] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState(null);
  // What the last test said, until something it tested changes:
  // `{ pending }`, or `{ good, text }`.
  const [tested, setTested] = useState(null);
  const testRef = useRef(0);

  const change = (set) => (value) => {
    set(value);
    setError(null);
    setTested(null);
    testRef.current += 1;
  };
  const hasKey = Boolean(provider?.has_key);
  const keyPage = keyPageFor(baseUrl);

  const test = async () => {
    const run = ++testRef.current;
    setTested({ pending: true });
    let next;
    try {
      const { result, models } = await apiClient.post("/providers/test", {
        protocol,
        base_url: baseUrl,
        key,
        ...(provider && !removeKey ? { provider_id: provider.id } : {}),
      });
      if (result === "ok") {
        next = { good: true, text: t("providers:form.testOk", { count: models }) };
      } else if (result === "no_list") {
        next = { good: true, text: t("providers:form.testNoList") };
      } else {
        next = { good: false, text: reasonText(result) };
      }
    } catch (failure) {
      next = { good: false, text: failureText(failure) };
    }
    if (run === testRef.current) setTested(next);
  };

  const save = async (event) => {
    event.preventDefault();
    setSaving(true);
    setError(null);
    try {
      const saved = provider
        ? await apiClient.patch(`/providers/${provider.id}`, {
            name,
            base_url: baseUrl,
            ...(key ? { key } : {}),
            ...(removeKey ? { remove_key: true } : {}),
          })
        : await apiClient.post("/providers/", { name, protocol, base_url: baseUrl, key });
      onSaved(saved);
    } catch (failure) {
      setError(failureText(failure));
      setSaving(false);
    }
  };

  return (
    <form
      data-testid="provider-form"
      // What is typed here reaches no log: a key is among it.
      data-private=""
      onSubmit={save}
      autoComplete="off"
      className="flex flex-col gap-5 rounded-xl border border-[var(--line-strong)] p-5"
    >
      <h3 className="text-[14px] font-semibold text-[var(--ink)]">
        {provider
          ? t("providers:form.editTitle", { name: provider.name })
          : t("providers:form.addTitle")}
      </h3>

      {!provider && (
        <div>
          <span className="mb-1.5 block text-[13px] text-[var(--ink-dim)]">
            {t("providers:form.protocol")}
          </span>
          <SegmentedControl
            label={t("providers:form.protocol")}
            value={protocol}
            onChange={change(setProtocol)}
            options={PROTOCOLS.map((value) => ({
              value,
              label: t(`providers:protocol.${value}`),
              testId: `provider-protocol-${value}`,
            }))}
          />
          <p className="mt-1.5 text-[12px] text-[var(--ink-faint)]">
            {t(`providers:form.protocolHint.${protocol}`)}
          </p>
        </div>
      )}

      <div className="grid gap-4 sm:grid-cols-2">
        <Labelled id={`${id}-name`} label={t("providers:form.name")}>
          <input
            id={`${id}-name`}
            data-testid="provider-name"
            value={name}
            maxLength={80}
            required
            onChange={(event) => change(setName)(event.target.value)}
            className={TEXT_FIELD}
          />
        </Labelled>
        <Labelled id={`${id}-url`} label={t("providers:form.baseUrl")}>
          <input
            id={`${id}-url`}
            data-testid="provider-url"
            value={baseUrl}
            required
            spellCheck={false}
            placeholder={ADDRESS_LIKE[protocol]}
            onChange={(event) => change(setBaseUrl)(event.target.value)}
            className={TEXT_FIELD}
          />
        </Labelled>
      </div>

      <div>
        <Labelled id={`${id}-key`} label={t("providers:form.key")}>
          <div className="relative">
            <input
              id={`${id}-key`}
              data-testid="provider-key"
              type={keyShown ? "text" : "password"}
              value={key}
              autoComplete="off"
              spellCheck={false}
              disabled={removeKey}
              placeholder={hasKey ? t("providers:form.keyKept") : t("providers:form.keyOptional")}
              onChange={(event) => change(setKey)(event.target.value)}
              className={`${TEXT_FIELD} pr-11`}
            />
            <button
              type="button"
              aria-label={t(keyShown ? "providers:form.hideKey" : "providers:form.showKey")}
              aria-pressed={keyShown}
              onClick={() => setKeyShown((shown) => !shown)}
              className="absolute inset-y-0 right-0 flex w-11 items-center justify-center text-[var(--ink-faint)] hover:text-[var(--ink)]"
            >
              {keyShown ? (
                <EyeOff aria-hidden className="h-4 w-4" />
              ) : (
                <Eye aria-hidden className="h-4 w-4" />
              )}
            </button>
          </div>
        </Labelled>
        <p
          data-testid="provider-key-location"
          className="mt-1.5 flex items-start gap-1.5 text-[12px] leading-relaxed text-[var(--ink-faint)]"
        >
          <Lock aria-hidden className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          {t(keyLocation === "file" ? "providers:form.keyInFile" : "providers:form.keyInSystem")}
        </p>
        <div className="mt-1.5 flex flex-wrap gap-x-5 gap-y-1 text-[12px]">
          {keyPage && (
            <a
              href={keyPage}
              target="_blank"
              rel="noreferrer"
              data-testid="provider-get-key"
              className="text-[var(--ink-dim)] underline underline-offset-2 hover:text-[var(--ink)]"
            >
              {t("providers:form.getKey", { host: new URL(keyPage).hostname })}
            </a>
          )}
          {hasKey && (
            <label className="flex items-center gap-1.5 text-[var(--ink-dim)]">
              <input
                type="checkbox"
                data-testid="provider-remove-key"
                checked={removeKey}
                onChange={(event) => {
                  change(setRemoveKey)(event.target.checked);
                  setKey("");
                }}
              />
              {t("providers:form.removeKey")}
            </label>
          )}
        </div>
      </div>

      {error && (
        <p role="alert" data-testid="provider-error" className="text-[13px] text-red-300/90">
          {error}
        </p>
      )}

      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          data-testid="provider-test"
          onClick={test}
          disabled={!baseUrl.trim() || Boolean(tested?.pending)}
          className={`${QUIET_BUTTON} border border-[var(--line-strong)]`}
        >
          <Plug aria-hidden className="h-4 w-4" />
          {t("providers:form.test")}
        </button>
        <span
          role="status"
          data-testid="provider-test-result"
          className={`flex min-w-0 flex-1 items-center gap-1.5 text-[13px] ${
            tested?.good === false ? "text-red-300/90" : "text-[var(--ink-dim)]"
          }`}
        >
          {tested?.good && <Check aria-hidden className="h-4 w-4 shrink-0" />}
          {tested && (tested.pending ? t("providers:form.testing") : tested.text)}
        </span>
        <button type="button" onClick={onCancel} disabled={saving} className={QUIET_BUTTON}>
          {t("common:actions.cancel")}
        </button>
        <button
          type="submit"
          data-testid="provider-save"
          disabled={saving || !name.trim() || !baseUrl.trim()}
          className={PRIMARY_BUTTON}
        >
          {saving ? t("providers:form.saving") : t("common:actions.save")}
        </button>
      </div>
    </form>
  );
}

function Labelled({ id, label, children }) {
  return (
    <div>
      <label htmlFor={id} className="mb-1.5 block text-[13px] text-[var(--ink-dim)]">
        {label}
      </label>
      {children}
    </div>
  );
}

Labelled.propTypes = {
  id: PropTypes.string.isRequired,
  label: PropTypes.string.isRequired,
  children: PropTypes.node.isRequired,
};

ProviderForm.propTypes = {
  provider: PROVIDER,
  keyLocation: PropTypes.oneOf(["system", "file"]).isRequired,
  onSaved: PropTypes.func.isRequired,
  onCancel: PropTypes.func.isRequired,
};
