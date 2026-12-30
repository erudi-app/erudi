import React, { useEffect, useMemo, useRef, useState } from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import { Search } from "lucide-react";
import ModelGrid from "./ModelGrid";
import { rankByFit } from "../utils/hardwareFit";
import { runnableFirst, runsHere } from "../utils/modelsPage";
import { paramCountLabel } from "../utils/paramCount";
import { formatNumber } from "../i18n/format";
import apiClient from "../services/api/client";
import { createLogger } from "../utils/logger";

const log = createLogger("HuggingFaceSearch");

const FOCUS_RING = "focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60";

const count = (value) => Number(value) || 0;
const SORTS = {
  fit: null, // the order rankByFit gives
  downloads: (a, b) => count(b.downloads) - count(a.downloads),
  likes: (a, b) => count(b.likes) - count(a.likes),
  smallest: (a, b) => (a.param_size || Infinity) - (b.param_size || Infinity),
  largest: (a, b) => (b.param_size || 0) - (a.param_size || 0),
};

const toModel = (hit) => ({
  name: hit.name,
  link: hit.link,
  category: hit.category,
  param_size: hit.param_size,
  // Measured download size, read from Hugging Face for each hit; null
  // when it could not be read in time, and the card shows the estimate.
  artifact_size_bytes: hit.artifact_size_bytes ?? null,
  quantized: hit.quantized,
  gated: hit.gated,
  runnable: true,
  // Details-modal fields, from the search hit. "Unknown" is the sentinel
  // the details modal compares against to hide an absent field.
  parameters: paramCountLabel(hit.param_size) || "Unknown",
  downloads: hit.downloads ? String(hit.downloads) : "Unknown",
  likes: hit.likes ? String(hit.likes) : "Unknown",
  pipeline: hit.pipeline_tag || "Unknown",
  publishedAt: hit.published_at ?? null,
});

/**
 * The page's one search, over the whole of Hugging Face for the models this
 * computer's engine loads (#122), with the catalog's domains as chips under
 * the box. The results of a search, or the models of the domain clicked, show
 * under the box in place of `children` (the models of the moment) until they
 * are closed: what runs on this computer first, whatever the sort.
 *
 * `domains` is `groupByCategory` over the official catalog rows.
 */
export default function HuggingFaceSearchPanel({
  range,
  domains,
  onDownload,
  onInfo,
  isInstalled,
  children,
}) {
  const { t } = useTranslation();
  const [query, setQuery] = useState("");
  // What shows under the box: null (the children), { term, hits, error } for
  // a search (`hits` null while it runs), or { domain }.
  const [view, setView] = useState(null);
  const [sortBy, setSortBy] = useState("fit");
  const inputRef = useRef(null);
  // The search whose answer is still wanted: an older one, or one closed
  // meanwhile, must not open over what the user asked since.
  const wantedRef = useRef(0);
  useEffect(() => () => void (wantedRef.current += 1), []);

  const searching = Boolean(view?.term) && view.hits === null;
  // The term being searched is still the one in the box: another one may
  // replace it at any time.
  const busy = searching && query.trim() === view.term;
  const domain = view?.domain ? domains.find((d) => d.category === view.domain) : null;

  const hits = view?.hits;
  const results = useMemo(() => {
    if (!hits) return [];
    if (!SORTS[sortBy]) return rankByFit(hits, range);
    return [...hits].sort(
      (a, b) => Number(runsHere(b, range)) - Number(runsHere(a, range)) || SORTS[sortBy](a, b)
    );
  }, [hits, sortBy, range]);

  const runSearch = async () => {
    const term = query.trim();
    if (!term || busy) return;
    wantedRef.current += 1;
    const mine = wantedRef.current;
    setSortBy("fit");
    // Searching Hugging Face needs the internet: say so plainly instead of
    // returning an empty "no matches" or throwing.
    if (navigator.onLine === false) {
      setView({ term, hits: [], error: "models:search.offline" });
      return;
    }
    setView({ term, hits: null });
    let answer;
    try {
      const data = await apiClient.get(`/llms/search/huggingface?q=${encodeURIComponent(term)}`);
      answer = { term, hits: data.map(toModel) };
    } catch (err) {
      log.error("HF search failed:", err);
      // A failed fetch here is a request error (timeout, HF unreachable, 5xx),
      // not proof the computer is offline (#210).
      answer = { term, hits: [], error: "models:search.unreachable" };
    }
    if (wantedRef.current === mine) setView(answer);
  };

  // The box keeps what was typed and not searched yet.
  const dropSearchedTerm = () => {
    if (query.trim() === view?.term) setQuery("");
  };

  const close = () => {
    wantedRef.current += 1;
    dropSearchedTerm();
    setView(null);
    // The button that had the focus goes with the results.
    inputRef.current?.focus();
  };

  const openDomain = (category) => {
    wantedRef.current += 1;
    dropSearchedTerm();
    setView(view?.domain === category ? null : { domain: category });
  };

  const closeButton = (
    <button
      type="button"
      data-testid="hf-search-clear"
      onClick={close}
      className={`text-xs text-[var(--ink-dim)] hover:text-[var(--ink)] rounded transition-colors ${FOCUS_RING}`}
    >
      {domain ? t("models:search.closeDomain") : t("models:search.clear")}
    </button>
  );
  const grid = { range, onDownload, onInfo, isInstalled };

  // What shows under the box, in one sentence: its title, and what a screen
  // reader hears when it changes.
  let said = "";
  if (searching) said = t("models:search.searchingFor", { query: view.term });
  else if (view?.error) said = t(view.error);
  else if (view?.term && results.length === 0)
    said = t("models:search.noMatch", { term: view.term });
  else if (view?.term)
    said = t("models:search.resultsFor", { count: results.length, term: view.term });
  else if (domain)
    said = t("models:search.domainModels", { count: domain.models.length, domain: domain.label });

  const renderSearch = () => {
    if (searching) {
      return (
        <div className="flex items-center justify-between gap-4">
          <p className="flex items-center gap-2 text-xs text-[var(--ink-dim)]">
            <span className="w-2 h-2 rounded-full bg-[var(--fit-good)] animate-pulse" />
            {said}
          </p>
          {closeButton}
        </div>
      );
    }
    if (results.length === 0) {
      return (
        <div className="flex items-start justify-between gap-4">
          <p
            className={`text-sm ${view.error ? "text-[var(--fit-tight)]" : "text-[var(--ink-dim)]"}`}
          >
            {said}
          </p>
          <span className="shrink-0">{closeButton}</span>
        </div>
      );
    }
    return (
      <ModelGrid
        subject={`${view.term}-${sortBy}`}
        testId="hf-search-results"
        label={said}
        title={<h2 className="text-[13px] text-[var(--ink-dim)]">{said}</h2>}
        actions={
          <>
            <select
              value={sortBy}
              aria-label={t("models:search.sortLabel")}
              onChange={(e) => setSortBy(e.target.value)}
              className={`text-xs rounded-lg border border-[var(--line)] bg-[var(--canvas)] text-[var(--ink-dim)] pl-2.5 pr-8 py-1 cursor-pointer ${FOCUS_RING}`}
            >
              {Object.keys(SORTS).map((key) => (
                <option key={key} value={key}>
                  {t(`models:search.sort.${key}`)}
                </option>
              ))}
            </select>
            {closeButton}
          </>
        }
        models={results}
        {...grid}
      />
    );
  };

  const renderDomain = () => {
    return (
      <ModelGrid
        subject={domain.category}
        testId="domain-models"
        label={said}
        title={<h2 className="text-[13px] text-[var(--ink-dim)]">{said}</h2>}
        actions={closeButton}
        models={runnableFirst(domain.models, range)}
        {...grid}
      />
    );
  };

  let shown = children;
  if (view?.term) shown = <section>{renderSearch()}</section>;
  else if (domain) shown = <section>{renderDomain()}</section>;

  return (
    <div data-testid="hf-search" className="space-y-9">
      {/* Always there: a live region inserted already filled is often not read. */}
      <p role="status" data-testid="hf-search-status" className="sr-only">
        {said}
      </p>
      <section className="rounded-2xl border border-[var(--line)] bg-[var(--surface)] p-5">
        <h2 className="eyebrow !text-[var(--fit-good)]">{t("models:search.title")}</h2>
        <p className="text-[13px] text-[var(--ink-dim)] mt-1.5 mb-4 max-w-xl">
          {t("models:search.description")}
        </p>

        <div className="flex items-center gap-2 rounded-xl border border-[var(--line-strong)] bg-[var(--canvas)] px-3 py-2.5 focus-within:border-[var(--fit-good)] transition-colors">
          <Search aria-hidden className="w-4 h-4 text-[var(--ink-faint)] flex-shrink-0" />
          <input
            ref={inputRef}
            data-testid="hf-search-input"
            type="text"
            value={query}
            aria-label={t("models:search.title")}
            onChange={(e) => setQuery(e.target.value)}
            // An input method composing (Chinese, Japanese): its Enter picks a
            // candidate, it does not search.
            onKeyDown={(e) => e.key === "Enter" && !e.nativeEvent.isComposing && runSearch()}
            placeholder={t("models:search.placeholder")}
            className="flex-1 min-w-0 bg-transparent border-0 text-sm text-[var(--ink)] placeholder-[var(--ink-faint)] focus:outline-none focus:ring-0"
          />
          <button
            type="button"
            data-testid="hf-search-submit"
            onClick={runSearch}
            disabled={!query.trim() || busy}
            className={`rounded-lg bg-[var(--fit-good)] text-[#07241d] px-4 py-1.5 text-[13px] font-medium transition-[filter] hover:brightness-110 disabled:opacity-30 disabled:cursor-not-allowed ${FOCUS_RING}`}
          >
            {busy ? t("models:search.searching") : t("common:actions.search")}
          </button>
        </div>

        {domains.length > 0 && (
          <div
            role="group"
            aria-label={t("models:search.byDomain")}
            className="mt-3 flex flex-wrap items-center gap-2"
          >
            <span aria-hidden className="text-[11px] text-[var(--ink-faint)] mr-1">
              {t("models:search.byDomain")}
            </span>
            {domains.map(({ category, label, models }) => (
              <button
                key={category}
                type="button"
                data-testid="domain-chip"
                data-domain={category}
                aria-pressed={domain?.category === category}
                onClick={() => openDomain(category)}
                className={`text-xs rounded-full border px-3 py-1 transition-colors ${FOCUS_RING} ${
                  domain?.category === category
                    ? "text-[var(--ink)] border-[var(--fit-good)]"
                    : "text-[var(--ink-dim)] border-[var(--line)] hover:text-[var(--ink)] hover:border-[var(--line-strong)]"
                }`}
              >
                {label}
                <span className="mono ml-1.5 text-[var(--ink-faint)]">
                  {formatNumber(models.length)}
                </span>
              </button>
            ))}
          </div>
        )}
      </section>

      {shown}
    </div>
  );
}

HuggingFaceSearchPanel.propTypes = {
  range: PropTypes.shape({ min: PropTypes.number, max: PropTypes.number }),
  domains: PropTypes.arrayOf(
    PropTypes.shape({
      category: PropTypes.string.isRequired,
      label: PropTypes.string.isRequired,
      models: PropTypes.array.isRequired,
    })
  ).isRequired,
  onDownload: PropTypes.func.isRequired,
  onInfo: PropTypes.func.isRequired,
  isInstalled: PropTypes.func.isRequired,
  children: PropTypes.node,
};
