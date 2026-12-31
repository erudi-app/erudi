import React, { useState } from "react";
import PropTypes from "prop-types";
import ExploreModelCard from "./ExploreModelCard";
import Pager from "./Pager";

const PAGE_SIZE = 4;

/**
 * Model cards, four per page, under a header line: `title` on the left,
 * `actions` and the pager on the right. The models of the moment, a search's
 * results and a domain's models all show in it. `label` names the list for a
 * screen reader. `subject` names what the list holds: another one starts again
 * from the first page, without remounting the header's controls.
 */
export default function ModelGrid({
  title,
  description,
  actions,
  label,
  subject,
  models,
  range,
  onDownload,
  onInfo,
  isInstalled,
  testId,
}) {
  const [turned, setTurned] = useState({ subject, page: 0 });
  const page = turned.subject === subject ? turned.page : 0;
  const pages = Math.ceil(models.length / PAGE_SIZE);
  // The list can shrink under the page shown (a refreshed catalog).
  const shown = Math.min(page, Math.max(0, pages - 1));

  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
        <div className="min-w-0">{title}</div>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 ml-auto">
          {actions}
          <Pager
            page={shown}
            count={pages}
            onChange={(next) => setTurned({ subject, page: next })}
            label={label}
          />
        </div>
      </div>
      {description && <p className="text-[13px] text-[var(--ink-dim)] mt-1.5">{description}</p>}
      <div data-testid={testId} className="model-grid mt-4">
        {models.slice(shown * PAGE_SIZE, (shown + 1) * PAGE_SIZE).map((model) => (
          <ExploreModelCard
            key={model.id ?? model.link}
            model={model}
            range={range}
            onDownload={onDownload}
            onInfo={onInfo}
            installed={isInstalled(model)}
          />
        ))}
      </div>
    </>
  );
}

ModelGrid.propTypes = {
  title: PropTypes.node.isRequired,
  description: PropTypes.string,
  actions: PropTypes.node,
  label: PropTypes.string.isRequired,
  subject: PropTypes.string,
  models: PropTypes.array.isRequired,
  range: PropTypes.shape({ min: PropTypes.number, max: PropTypes.number }),
  onDownload: PropTypes.func.isRequired,
  onInfo: PropTypes.func.isRequired,
  isInstalled: PropTypes.func.isRequired,
  testId: PropTypes.string,
};
