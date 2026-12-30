/**
 * The update of an installed model to its newer release, as the backend tells
 * it (docs/guides/llms.md, "Updating a model"): how far it is, and the
 * sentence of each refusal and of each way it stops.
 */
import i18n from "../i18n";

export const UPDATE_STAGE = Object.freeze({
  /** The new model is downloading; nothing of the old one changed. */
  DOWNLOADING: "downloading",
  /** The new model is checked, then the conversations and assistants move. */
  MOVING: "moving",
  /** They moved; the old model goes once no answer uses it. */
  DELETING: "deleting",
  UPDATED: "updated",
  /** Nothing moved: `error_code` says why. */
  NOT_APPLIED: "notApplied",
  /** Everything moved, and the old model could not be deleted. */
  NOT_DELETED: "notDeleted",
  /** The download failed or was cancelled: the job says which. */
  DOWNLOAD_ENDED: "downloadEnded",
});

const GOING_ON = [UPDATE_STAGE.DOWNLOADING, UPDATE_STAGE.MOVING, UPDATE_STAGE.DELETING];

/** Whether nothing more happens by itself. */
export const isUpdateOver = (stage) => !GOING_ON.includes(stage);

/** The stage of an update, from its download job. */
export function updateStage({ status, update }) {
  if (status === "failed" || status === "cancelled") return UPDATE_STAGE.DOWNLOAD_ENDED;
  if (status !== "completed") return UPDATE_STAGE.DOWNLOADING;
  if (update.state === "done") return UPDATE_STAGE.UPDATED;
  if (update.state === "not_applied") return UPDATE_STAGE.NOT_APPLIED;
  if (update.state === "moved") {
    return update.error_code ? UPDATE_STAGE.NOT_DELETED : UPDATE_STAGE.DELETING;
  }
  return UPDATE_STAGE.MOVING;
}

/** Every `error_code` of an update, and its sentence. */
export const UPDATE_ERROR_KEYS = {
  new_model_unusable: "models:updateEnded.unusable",
  loses_images: "models:updateEnded.losesImages",
  loses_tools: "models:updateEnded.losesTools",
  new_model_missing: "models:updateEnded.newModelMissing",
  move_failed: "models:updateEnded.moveFailed",
  delete_failed: "models:updateEnded.deleteFailed",
};

/**
 * Why the update of `name` to `target` stopped, and what the user can do. A
 * code this interface does not know reads as a move that failed: the old model
 * is as it was, and the update can be started again.
 */
export function updateErrorMessage(code, { name, target }) {
  const key = Object.hasOwn(UPDATE_ERROR_KEYS, code) ? code : "move_failed";
  return i18n.t(UPDATE_ERROR_KEYS[key], { name, target });
}

/**
 * The sentence of a 409 whose `error.detail` is `detail`, about the model
 * `name`: a refused update, or the delete or the re-bind of a model an update
 * needs. Null for any other refusal. `target_changed` and `disk_full` are not
 * here: the confirmation asks again with what they carry.
 */
export function updateRefusalMessage(detail, name) {
  switch (detail?.reason) {
    case "updating":
      return i18n.t(
        detail.downloading ? "models:updateRefused.downloading" : "models:updateRefused.finishing",
        { name }
      );
    case "no_update":
      return i18n.t("models:updateRefused.noUpdate", { name });
    case "download_running":
      return i18n.t("models:updateRefused.downloadRunning", { name });
    default:
      return null;
  }
}
