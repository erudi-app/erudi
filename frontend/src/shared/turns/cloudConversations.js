// Which conversations run on a cloud model (#901), from what the backend last
// said of each: every read of a conversation, its creation and a change of its
// model go through `noteConversation`. One not heard of yet counts as running
// on this computer: it waits for the engine, which is never wrong.

const inCloud = new Set();

/** A conversation as the backend answers it (`provider`: null on this computer). */
export function noteConversation(row) {
  if (!row || row.id === undefined || row.provider === undefined) return;
  if (row.provider) inCloud.add(String(row.id));
  else inCloud.delete(String(row.id));
}

export const runsInCloud = (id) => inCloud.has(String(id));

/** Test helper. */
export const forgetCloudConversations = () => inCloud.clear();
