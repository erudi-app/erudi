// The models a conversation can run on: those installed on this computer, then
// those of the cloud providers (#901), as one list. A cloud model is a row like
// an installed one, with its `provider`: `{ id, name, protocol, reach }`. So is a
// knowledge-base assistant made from one, which `/llms/local` lists: its
// documents are here.
// `reach` says what its address reaches: "computer" (Ollama or LM Studio here),
// "network" or "internet".

import { useSyncExternalStore } from "react";
import apiClient from "../services/api/client";
import { createLogger } from "./logger";

const log = createLogger("cloudModels");

const rowOf = ({ id, name, protocol, reach }, model) => ({
  ...model,
  category: "general",
  supports_tools_wire: model.supports_tools,
  provider: { id, name, protocol, reach },
});

/** The providers' own models; none when they cannot be read. */
export async function fetchCloudModels() {
  try {
    const providers = await apiClient.get("/providers/picker");
    if (!Array.isArray(providers)) return [];
    providers.forEach(({ id, reachable }) => noteReachable(id, reachable));
    return providers.flatMap((provider) =>
      (provider.models ?? []).map((model) => rowOf(provider, model))
    );
  } catch (error) {
    // The models of this computer are still offered.
    log.error("Failed to fetch the cloud models", error);
    return [];
  }
}

/**
 * Every model, those that run here first (a page that picks one by itself takes
 * the first), then the assistants on a cloud model and the providers' models.
 * `installed` is the read of `/llms/local` under way; the result fails when it
 * does.
 */
export async function withCloudModels(installed) {
  const [here, cloud] = await Promise.all([installed, fetchCloudModels()]);
  if (!Array.isArray(here)) return here;
  const away = here.filter((model) => model.provider);
  return [...here.filter((model) => !model.provider), ...away, ...cloud];
}

/** Whether what is sent to `provider` leaves this computer. */
export const leavesComputer = (provider) => Boolean(provider) && provider.reach !== "computer";

/**
 * `models` under one heading per place: `[{ provider, models }]`, this
 * computer's (`provider` null) first, then each provider's.
 */
export function modelSections(models) {
  const sections = new Map();
  for (const model of models) {
    const key = model.provider?.id ?? null;
    if (!sections.has(key)) sections.set(key, { provider: model.provider ?? null, models: [] });
    sections.get(key).models.push(model);
  }
  return [...sections.values()];
}

// ---------------------------------------------------------------------------
// Which providers cannot be reached, by id: asked when a picker opens.

let unreachable = Object.freeze({});
const listeners = new Set();

const publish = (next) => {
  unreachable = Object.freeze(next);
  listeners.forEach((listener) => listener());
};

function noteReachable(id, reachable) {
  if (Boolean(unreachable[id]) === (reachable === false)) return;
  publish({ ...unreachable, [id]: reachable === false });
}

/** Ask every provider whether it answers. */
export async function checkProviders() {
  try {
    const answers = await apiClient.post("/providers/check");
    publish(Object.fromEntries(answers.map(({ id, reachable }) => [id, !reachable])));
  } catch (error) {
    // Nothing is greyed on a guess: the last answers stand.
    log.warn("Could not ask the providers whether they answer", error);
  }
}

const subscribe = (listener) => {
  listeners.add(listener);
  return () => listeners.delete(listener);
};

/** `{ [providerId]: true }` for each provider that cannot be reached. */
export const useUnreachableProviders = () => useSyncExternalStore(subscribe, () => unreachable);

/** Test helper. */
export const forgetReachability = () => publish({});
