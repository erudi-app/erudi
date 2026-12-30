import React, { useId, useRef, useState } from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import ExploreModelCard from "./ExploreModelCard";
import Pager from "./Pager";

const keyOf = (model) => model.id ?? model.link;

/**
 * The recommendations for this computer, one at a time: the model's card, the
 * numbered tabs under it and a pager. The tabs follow the ARIA tabs pattern:
 * one Tab stop, the arrows, Home and End move and select.
 */
export default function RecommendationCarousel({ models, range, onDownload, onInfo }) {
  const { t } = useTranslation();
  const panelId = useId();
  const tabRefs = useRef([]);
  // The model shown, not its place: when the first one is installed and
  // leaves the list, the card on screen stays.
  const [shownKey, setShownKey] = useState(null);
  const index = Math.max(
    0,
    models.findIndex((m) => keyOf(m) === shownKey)
  );
  if (models.length === 0) return null;

  const show = (next) => setShownKey(keyOf(models[next]));
  const onKeyDown = (e) => {
    const last = models.length - 1;
    const next = {
      ArrowRight: index === last ? 0 : index + 1,
      ArrowLeft: index === 0 ? last : index - 1,
      Home: 0,
      End: last,
    }[e.key];
    if (next === undefined) return;
    e.preventDefault();
    show(next);
    tabRefs.current[next]?.focus();
  };
  const tabId = (i) => `${panelId}-tab-${i}`;

  return (
    <section data-testid="recommendations">
      <div className="flex items-center justify-between gap-4 mb-4 min-h-6">
        <h2 className="eyebrow">{t("landing:recommended.eyebrow")}</h2>
        <Pager
          page={index}
          count={models.length}
          onChange={show}
          label={t("landing:recommended.eyebrow")}
        />
      </div>
      <div role="tabpanel" id={panelId} aria-labelledby={tabId(index)}>
        <ExploreModelCard
          featured
          model={models[index]}
          range={range}
          onDownload={onDownload}
          onInfo={onInfo}
        />
      </div>
      <div
        role="tablist"
        aria-label={t("landing:recommended.eyebrow")}
        className="flex flex-wrap gap-x-6 gap-y-1 mt-3 px-1"
      >
        {models.map((model, i) => (
          <button
            key={keyOf(model)}
            ref={(el) => {
              tabRefs.current[i] = el;
            }}
            type="button"
            role="tab"
            id={tabId(i)}
            aria-selected={i === index}
            aria-controls={panelId}
            tabIndex={i === index ? 0 : -1}
            onClick={() => show(i)}
            onKeyDown={onKeyDown}
            className={`pb-1.5 text-sm border-b-2 rounded-t-sm transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60 ${
              i === index
                ? "text-[var(--ink)] border-[var(--fit-good)]"
                : "text-[var(--ink-dim)] border-transparent hover:text-[var(--ink)]"
            }`}
          >
            {t("landing:recommended.tab", { number: i + 1, name: model.name })}
          </button>
        ))}
      </div>
    </section>
  );
}

RecommendationCarousel.propTypes = {
  models: PropTypes.array.isRequired,
  range: PropTypes.shape({ min: PropTypes.number, max: PropTypes.number }),
  onDownload: PropTypes.func.isRequired,
  onInfo: PropTypes.func.isRequired,
};
