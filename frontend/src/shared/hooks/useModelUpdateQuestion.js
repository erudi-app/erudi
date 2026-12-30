import { useCallback, useState } from "react";
import { API_BASE_URL } from "../../config/api";
import { tracedFetch } from "../../services/api/client";
import { useDownloadModal } from "../../contexts/DownloadModalContext";
import { failureForLog, requestErrorText, responseError } from "../../utils/apiErrors";
import { createLogger } from "../../utils/logger";
import { updateRefusalMessage } from "../../utils/modelUpdate";
import i18n from "../../i18n";

const log = createLogger("ModelUpdate");

const refusalText = (error, name) =>
  updateRefusalMessage(error.payload, name) ??
  i18n.t("models:updateRefused.failed", { name, detail: requestErrorText(error) });

/**
 * The question before an installed model is updated: `ask(model)` reads what
 * the update does (`GET /llms/{id}/update`), `question` is then what
 * `UpdateModelModal` shows (`{preview, changed, starting}`, null when nothing
 * is asked), and `confirm(keepOld)` starts it. The backend computes the update
 * again at the start: a release that changed or a disk that filled up since
 * comes back as the same question with the new facts. Any other refusal closes
 * it and is given to `onRefused` as a sentence, since the page's list is then
 * out of date.
 */
export default function useModelUpdateQuestion({ onRefused }) {
  const { startUpdate } = useDownloadModal();
  const [question, setQuestion] = useState(null);
  const [asking, setAsking] = useState(false);

  const ask = useCallback(
    async (model) => {
      setAsking(true);
      try {
        const res = await tracedFetch(`${API_BASE_URL}/llms/${model.id}/update`);
        if (!res.ok) throw await responseError(res);
        setQuestion({ preview: await res.json(), changed: false, starting: false });
      } catch (error) {
        log.warn(`No update preview for model ${model.id}`, failureForLog(error));
        onRefused(refusalText(error, model.name));
      } finally {
        setAsking(false);
      }
    },
    [onRefused]
  );

  const confirm = useCallback(
    async (keepOld) => {
      const { preview } = question;
      setQuestion({ ...question, starting: true });
      try {
        await startUpdate(preview, keepOld);
        setQuestion(null);
      } catch (error) {
        log.warn(`The update of model ${preview.llm_id} did not start`, failureForLog(error));
        const { reason, ...facts } = error.payload ?? {};
        if (reason === "target_changed") {
          setQuestion({ preview: facts.preview, changed: true, starting: false });
        } else if (reason === "disk_full") {
          setQuestion({
            preview: { ...preview, ...facts, enough_disk: false },
            changed: false,
            starting: false,
          });
        } else {
          setQuestion(null);
          onRefused(refusalText(error, preview.name));
        }
      }
    },
    [question, startUpdate, onRefused]
  );

  const dismiss = useCallback(() => setQuestion(null), []);

  return { question, asking, ask, confirm, dismiss };
}
