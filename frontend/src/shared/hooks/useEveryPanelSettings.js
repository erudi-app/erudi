import { useMemo } from "react";
import { SETTING_FIELDS } from "./useConversationSettings";
import { webSearchUnavailabilityReason } from "../../utils/modelCapabilities";

/**
 * The settings of every panel of the Arena as one, for the windows its
 * composer's commands open: the same shape as a conversation's
 * (`useConversationSettings`), read and written through the panels' own
 * (`sides`, `{settings, model}` each). A value the panels do not share is
 * undefined, one not read yet null; `setField` saves on every panel. Web search
 * is asked only of the panels whose model can run it: `webSearchReason` is why
 * none can, or null, and `webSearchPartial` whether only some can.
 */
export default function useEveryPanelSettings(sides) {
  return useMemo(() => {
    const cannotSearch = (side) => webSearchUnavailabilityReason(side.model) !== null;
    const searchers = sides.filter((side) => !cannotSearch(side));
    const concerned = (field) =>
      field === "web_search_enabled" && searchers.length > 0 ? searchers : sides;
    const shared = (read) => {
      const values = new Set(read);
      if (values.has(null) || values.size === 0) return null;
      return values.size === 1 ? [...values][0] : undefined;
    };
    const values = Object.fromEntries(
      ["llm_id", ...SETTING_FIELDS].map((field) => [
        field,
        shared(concerned(field).map((side) => side.settings.values[field])),
      ])
    );
    return {
      everyPanel: true,
      isDraft: false,
      values,
      saveFailed: sides.some((side) => side.settings.saveFailed),
      webSearchReason:
        sides.length > 0 && searchers.length === 0
          ? webSearchUnavailabilityReason(sides[0].model)
          : null,
      webSearchPartial: searchers.length > 0 && searchers.length < sides.length,
      getValues: () => values,
      setField: (field, value) =>
        concerned(field).forEach((side) => side.settings.setField(field, value)),
    };
  }, [sides]);
}
