// What a stored message of the user carried, read back for the composer (an
// edit's inline composer, the take-back of a finished exchange): its record
// (`MessageResponse.attachments`: the words as typed, the images' paths, the
// documents' paths), with each image read again from its file through the
// main process (`fsAPI.readImageAsDataURL`), whose checks refuse what is not
// an image or is too large. A row stored before the record existed gives its
// readable text and nothing else.

import { createLogger } from "./logger";
import { getDisplayContent } from "./messageContent";

const log = createLogger("messageRecord");

const pathsOf = (value) => (Array.isArray(value) ? value.filter((p) => typeof p === "string") : []);

/**
 * `{question, images, imagePaths, attachments}` of a stored message of the
 * user, as the turn store and the composer take a message: `images` the data
 * URLs of the images that could be read, `imagePaths` their paths (in the
 * same order), `attachments` the documents' paths. An image that cannot be
 * read (moved, deleted, refused) is left out, with one WARNING.
 */
export async function readMessageRecord(row) {
  const record = row?.attachments && typeof row.attachments === "object" ? row.attachments : null;
  const question =
    typeof record?.question === "string" ? record.question : getDisplayContent(row?.content ?? "");
  const paths = pathsOf(record?.image_paths).filter(Boolean);
  const reader = typeof window !== "undefined" ? window.fsAPI?.readImageAsDataURL : null;
  const images = [];
  const imagePaths = [];
  for (const path of paths) {
    let result = null;
    try {
      result = reader ? await reader(path) : null;
    } catch (error) {
      result = null;
      log.warn(`Could not read the image ${path} of message ${row?.id}`, error);
    }
    if (result?.ok) {
      images.push(result.dataUrl);
      imagePaths.push(path);
    } else if (result) {
      log.warn(`The image ${path} of message ${row?.id} was not read: ${result.reason}`);
    }
  }
  return { question, images, imagePaths, attachments: pathsOf(record?.attachments) };
}
