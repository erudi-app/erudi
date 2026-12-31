import React, { useCallback, useEffect, useRef, useState } from "react";
import PropTypes from "prop-types";
import { RefreshCw, Search, X } from "lucide-react";
import { useTranslation } from "react-i18next";
import apiClient from "../../services/api/client";
import { formatNumber } from "../../i18n/format";
import { failureText } from "../../utils/providers";
import { PROVIDER, QUIET_BUTTON, TEXT_FIELD } from "./shared";
import useDebouncedValue from "../../shared/hooks/useDebouncedValue";
import Pager from "../Pager";
import ToggleSwitch from "../ToggleSwitch";

const SEARCH_DELAY_MS = 200;
const COLUMNS = "grid grid-cols-[minmax(0,1fr)_9.75rem_9.5rem] items-center gap-4 px-4";

/**
 * The models of `provider` (#901): a page of its list, the ones the picker
 * shows first, with a search, a switch and the context window of each (a click
 * changes it: many services do not say theirs). "Refresh the list" reads it at
 * the provider again; a model the list does not have is added by its
 * identifier. `onChange` gets the provider when its counts changed.
 */
export default function ProviderModels({ provider, onChange }) {
  const { t } = useTranslation();
  const { id, name } = provider;
  const [typed, setTyped] = useState("");
  const search = useDebouncedValue(typed.trim(), SEARCH_DELAY_MS);
  const [page, setPage] = useState(1);
  const [answer, setAnswer] = useState(null);
  const [error, setError] = useState(null);
  const [refreshing, setRefreshing] = useState(false);
  const [newId, setNewId] = useState("");
  // A page read late never replaces the one asked for after it.
  const readRef = useRef(0);

  const read = useCallback(
    (q, number) => {
      const run = ++readRef.current;
      const query = new URLSearchParams({ q, page: String(number) });
      apiClient.get(`/providers/${id}/models?${query}`).then(
        (body) => {
          if (run === readRef.current) setAnswer(body);
        },
        (failure) => {
          if (run === readRef.current) setError(failureText(failure));
        }
      );
    },
    [id]
  );

  // `models_listed`: the list changed at the provider or in the form.
  useEffect(() => {
    read(search, page);
  }, [read, search, page, provider.models_listed]);

  /** Runs `change`, says why when it fails, and reads the page again. */
  const run = async (change) => {
    setError(null);
    try {
      return await change();
    } catch (failure) {
      setError(failureText(failure));
      return null;
    } finally {
      read(search, page);
    }
  };

  const refresh = async () => {
    setRefreshing(true);
    const updated = await run(() => apiClient.post(`/providers/${id}/refresh`));
    setRefreshing(false);
    if (updated) onChange(updated);
  };
  const setShown = async (model, shown) => {
    // Where it is in the list does not move under the pointer until a new read.
    setAnswer((current) => ({
      ...current,
      models: current.models.map((m) => (m.id === model.id ? { ...m, in_picker: shown } : m)),
    }));
    setError(null);
    try {
      await apiClient.patch(`/providers/${id}/models/${model.id}`, { in_picker: shown });
      onChange({ ...provider, models_shown: provider.models_shown + (shown ? 1 : -1) });
    } catch (failure) {
      setError(failureText(failure));
      read(search, page);
    }
  };
  const setContext = (model, tokens) =>
    run(() => apiClient.patch(`/providers/${id}/models/${model.id}`, { context_window: tokens }));
  const addById = async (event) => {
    event.preventDefault();
    const added = await run(() => apiClient.post(`/providers/${id}/models`, { model: newId }));
    if (!added) return;
    setNewId("");
    onChange({
      ...provider,
      models_listed: provider.models_listed + 1,
      models_shown: provider.models_shown + 1,
    });
  };
  const remove = async (model) => {
    const removed = await run(async () => {
      await apiClient.delete(`/providers/${id}/models/${model.id}`);
      return true;
    });
    if (!removed) return;
    onChange({
      ...provider,
      models_listed: provider.models_listed - 1,
      models_shown: provider.models_shown - (model.in_picker ? 1 : 0),
    });
  };

  const models = answer?.models ?? [];
  return (
    <div data-testid="provider-models" className="flex flex-col gap-3 px-5 pb-5 pt-4">
      <div className="flex items-start justify-between gap-4">
        <p className="max-w-md text-[13px] leading-relaxed text-[var(--ink-dim)]">
          {t("providers:models.offered", { count: provider.models_listed, name })}
        </p>
        <button
          type="button"
          data-testid="provider-refresh"
          onClick={refresh}
          disabled={refreshing}
          className={`${QUIET_BUTTON} -mr-3 !px-3`}
        >
          <RefreshCw aria-hidden className={`h-4 w-4 ${refreshing ? "animate-spin" : ""}`} />
          {t("providers:models.refresh")}
        </button>
      </div>

      <div className="relative">
        <Search
          aria-hidden
          className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--ink-faint)]"
        />
        <input
          type="search"
          data-testid="provider-models-search"
          aria-label={t("providers:models.search")}
          placeholder={t("providers:models.search")}
          value={typed}
          onChange={(event) => {
            setTyped(event.target.value);
            setPage(1);
          }}
          className={`${TEXT_FIELD} pl-10`}
        />
      </div>

      {error && (
        <p role="alert" className="text-[13px] text-red-300/90">
          {error}
        </p>
      )}

      {answer && models.length === 0 && (
        <p className="px-4 py-2 text-[13px] text-[var(--ink-faint)]">
          {t(provider.models_listed === 0 ? "providers:models.empty" : "providers:models.none")}
        </p>
      )}
      {models.length > 0 && (
        <div role="table" aria-label={t("providers:row.models", { name })}>
          <div
            role="row"
            className={`${COLUMNS} pb-1.5 text-[11px] font-semibold uppercase tracking-[0.08em] text-[var(--ink-faint)]`}
          >
            <span role="columnheader">{t("providers:models.column.model")}</span>
            <span role="columnheader">{t("providers:models.column.context")}</span>
            <span role="columnheader" className="text-right">
              {t("providers:models.column.shown")}
            </span>
          </div>
          <div className="divide-y divide-[var(--line)] rounded-xl border border-[var(--line)]">
            {models.map((model) => (
              <div
                key={model.id}
                role="row"
                data-testid="provider-model"
                data-model={model.model}
                className={`${COLUMNS} py-2.5`}
              >
                <span
                  role="cell"
                  title={model.model}
                  className="flex min-w-0 items-center gap-2 text-[14px] text-[var(--ink)]"
                >
                  <span className="truncate">{model.name}</span>
                  {model.by_hand && (
                    <button
                      type="button"
                      aria-label={t("providers:models.remove", { name: model.name })}
                      onClick={() => remove(model)}
                      className="text-[var(--ink-faint)] hover:text-[var(--ink)]"
                    >
                      <X aria-hidden className="h-3.5 w-3.5" />
                    </button>
                  )}
                </span>
                <span role="cell">
                  <ContextWindow model={model} onChange={(tokens) => setContext(model, tokens)} />
                </span>
                <span role="cell" className="flex justify-end">
                  <ToggleSwitch
                    checked={model.in_picker}
                    onChange={(shown) => setShown(model, shown)}
                    label={t("providers:models.toggle", { name: model.name })}
                  />
                </span>
              </div>
            ))}
          </div>
          <div className="flex items-center justify-between gap-4 px-1 pt-2 text-[12px] text-[var(--ink-faint)]">
            {t("providers:models.order")}
            <Pager
              page={answer.page - 1}
              count={answer.pages}
              onChange={(next) => setPage(next + 1)}
              label={t("providers:models.pages")}
            />
          </div>
        </div>
      )}

      <form onSubmit={addById} className="flex items-center gap-3">
        <input
          data-testid="provider-model-id"
          aria-label={t("providers:models.addLabel")}
          placeholder={t("providers:models.addLabel")}
          value={newId}
          maxLength={200}
          spellCheck={false}
          onChange={(event) => setNewId(event.target.value)}
          className={TEXT_FIELD}
        />
        <button
          type="submit"
          data-testid="provider-model-add"
          disabled={!newId.trim()}
          className={`${QUIET_BUTTON} border border-[var(--line-strong)]`}
        >
          {t("providers:models.add")}
        </button>
      </form>
    </div>
  );
}

/** "128K tokens"; a click turns it into a field, Enter or leaving it saves. */
function ContextWindow({ model, onChange }) {
  const { t } = useTranslation();
  const [draft, setDraft] = useState(null);
  const size = formatNumber(model.context_window, { notation: "compact" });

  const save = () => {
    const tokens = Number(draft);
    setDraft(null);
    if (Number.isInteger(tokens) && tokens >= 1024 && tokens !== model.context_window) {
      onChange(tokens);
    }
  };
  if (draft === null) {
    return (
      <button
        type="button"
        aria-label={t("providers:models.editContext", { name: model.name })}
        onClick={() => setDraft(String(model.context_window))}
        className="rounded-md text-left text-[12px] text-[var(--ink-faint)] hover:text-[var(--ink)] focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60"
      >
        {t(model.context_known ? "providers:models.context" : "providers:models.contextAssumed", {
          size,
        })}
      </button>
    );
  }
  return (
    <input
      type="number"
      min={1024}
      autoFocus
      aria-label={t("providers:models.contextField", { name: model.name })}
      value={draft}
      onChange={(event) => setDraft(event.target.value)}
      onBlur={save}
      onKeyDown={(event) => {
        if (event.key === "Enter") event.currentTarget.blur();
        if (event.key === "Escape") {
          event.stopPropagation();
          setDraft(null);
        }
      }}
      className="w-full rounded-md border border-[var(--line-strong)] bg-[var(--canvas)] px-2 py-1 text-[12px] text-[var(--ink)]"
    />
  );
}

ContextWindow.propTypes = {
  model: PropTypes.shape({
    name: PropTypes.string.isRequired,
    context_window: PropTypes.number.isRequired,
    context_known: PropTypes.bool.isRequired,
  }).isRequired,
  onChange: PropTypes.func.isRequired,
};

ProviderModels.propTypes = {
  provider: PROVIDER.isRequired,
  onChange: PropTypes.func.isRequired,
};
