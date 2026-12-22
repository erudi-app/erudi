// A clipboard image the app saved lives in the data folder's `pasted-images`
// folder (main's image:savePasted; the folder name is pinned with the backend
// in backend/tests/fixtures/runtime_paths_layout.json). The renderer is not
// told the data folder's location, so the folder is recognized by its name,
// as the last folder of the path. A take-back deletes the pasted images of
// the questions it removes (never a file picked from disk): such a path is
// handed back empty, and the composer saves the image again from its bytes.
const PASTED_IMAGES_FOLDER = "pasted-images";

/** Whether `path` is the file of an image pasted into a message. */
export const isPastedImagePath = (path) =>
  typeof path === "string" && path.split(/[\\/]/).slice(-2, -1)[0] === PASTED_IMAGES_FOLDER;

/** A composer item whose pasted images' files are gone: their paths emptied. */
export const withoutPastedImageFiles = (item) => ({
  ...item,
  imagePaths: item.imagePaths.map((path) => (isPastedImagePath(path) ? "" : path)),
});
