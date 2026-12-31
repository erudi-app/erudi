import React, { useState, useEffect, useMemo, useRef, useCallback } from "react";
import PropTypes from "prop-types";
import { useNavigate } from "react-router-dom";
import { useTranslation } from "react-i18next";
import InstalledModelRow from "../components/InstalledModelRow";
import MachineReadout from "../components/MachineReadout";
import HuggingFaceSearchPanel from "../components/HuggingFaceSearchPanel";
import ModelGrid from "../components/ModelGrid";
import RecommendationCarousel from "../components/RecommendationCarousel";
import ModelInfoModal from "../components/modals/ModelInfoModal";
import DeleteModelModal from "../components/modals/DeleteModelModal";
import MessageModal from "../components/modals/MessageModal";
import UpdateModelModal from "../components/modals/UpdateModelModal";
import { useDownloadModal } from "../contexts/DownloadModalContext";
import { RefreshCcw } from "lucide-react";
import { API_BASE_URL } from "../config/api";
import apiClient, { tracedFetch } from "../services/api/client";
import { transformAppStartupInfo } from "../utils/hardwareTransform";
import { createLogger } from "../utils/logger";
import { homeWithModelPath, knowledgeBaseWithModelPath } from "../utils/routes";
import { groupByCategory, installedRepoKeys, isInstalledIn } from "../utils/modelCatalog";
import {
  downloadWarning,
  latestReleases,
  pickRecommendations,
  runnableFirst,
} from "../utils/modelsPage";
import { useCatalogUpdate } from "../shared/hooks/useCatalogUpdate";
import useModelUpdateQuestion from "../shared/hooks/useModelUpdateQuestion";
import { isUpdateOver, updateRefusalMessage } from "../utils/modelUpdate";
import { responseError } from "../utils/apiErrors";
import { paramCountLabel } from "../utils/paramCount";
import { fetchCloudModels } from "../utils/cloudModels";
import { isKbAssistant, findBaseModelName, offeredModels } from "../utils/modelWeights";
import { fetchDeleteDependents, readDeleteConflict } from "../utils/deleteGuard";

/** A list the page could not read, in its place, with the way to ask again. */
function FailedRead({ message, onTryAgain }) {
  const { t } = useTranslation();
  return (
    <div role="alert" className="flex flex-wrap items-center gap-x-4 gap-y-2 text-sm">
      <p className="text-[var(--ink-dim)]">{message}</p>
      <button
        type="button"
        onClick={onTryAgain}
        className="rounded-lg border border-[var(--line-strong)] px-3 py-1 text-[13px] text-[var(--ink)] hover:border-[var(--fit-good)] transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60"
      >
        {t("landing:messages.tryAgain")}
      </button>
    </div>
  );
}

FailedRead.propTypes = {
  message: PropTypes.string.isRequired,
  onTryAgain: PropTypes.func.isRequired,
};

export default function LandingPage() {
  const log = createLogger("LandingPage");
  const { t } = useTranslation();

  const { open, completionCount, isDownloading, updates = [] } = useDownloadModal();
  const navigate = useNavigate();
  const [hardwareInfo, setHardwareInfo] = useState(null);
  const [machineDetail, setMachineDetail] = useState(null);
  const [loading, setLoading] = useState(true);
  const [localModels, setLocalModels] = useState([]);
  const [remoteModels, setRemoteModels] = useState([]);
  // The models of the cloud providers (#901): an assistant can be bound to one.
  const [cloudModels, setCloudModels] = useState([]);
  const [modelsLoading, setModelsLoading] = useState(true);
  // A list whose last read failed. It is said only while there is nothing older
  // to show, which would read as "no model".
  const [failedReads, setFailedReads] = useState({ local: false, remote: false });
  // Only the first read shows the loading state: a later reload keeps the
  // lists on screen until the new data replaces them.
  const modelsShownRef = useRef(false);
  const [selectedModelInfo, setSelectedModelInfo] = useState(null);
  const [errorMessage, setErrorMessage] = useState("");
  const [successMessage, setSuccessMessage] = useState("");
  const [deleteConfirmation, setDeleteConfirmation] = useState({
    show: false,
    model: null,
    dependents: null,
  });
  // Helper function to parse model metadata
  const parseMetadata = (metadataString) => {
    if (!metadataString) {
      return {};
    }
    try {
      const lines = metadataString.split("\n");
      const metadata = {};
      lines.forEach((line) => {
        const trimmedLine = line.trim();
        if (trimmedLine.includes(":")) {
          const [key, ...valueParts] = trimmedLine.split(":");
          const value = valueParts.join(":").trim();
          const cleanKey = key.trim().toLowerCase().replace(/\s+/g, "_");
          metadata[cleanKey] = value;
        }
      });
      return metadata;
    } catch (error) {
      return {};
    }
  };

  const unknown = t("common:status.unknown");

  const transformRemote = (model) => {
    const metadata = parseMetadata(model.model_metadata);
    return {
      id: model.id,
      name: model.name,
      size: metadata.size || unknown,
      // Fields the details modal reads, derived from the parsed metadata.
      parameters: metadata.parameters || paramCountLabel(model.param_size) || unknown,
      downloads: metadata.downloads || unknown,
      likes: metadata.likes || unknown,
      author: metadata.author || unknown,
      library: metadata.library || unknown,
      pipeline: metadata.pipeline || unknown,
      lastUpdate: metadata.last_modified || unknown,
      // ISO publication date, or null: the cards print nothing for null (#561).
      publishedAt: model.published_at ?? null,
      description: model.description,
      runnable: model.runnable !== false,
      category: model.category || "general",
      type: model.type,
      param_size: model.param_size,
      // Measured download size when the backend has one (#387); the size
      // line is formatted at render time from these fields.
      artifact_size_bytes: model.artifact_size_bytes,
      link: model.link,
      quantized: model.quantized,
      // Resolved sampling defaults (#388): the details modal reads `source`
      // to say when the publisher gives no recommendation.
      sampling_defaults: model.sampling_defaults,
      // What the page's sections and the recommendation's card read.
      catalog_facts: model.catalog_facts,
      conversational: model.conversational,
      generation_hints: model.generation_hints,
      // Context windows: trained (a fact of the model) and allocated (what
      // the engine's loaded child runs with; null unless this model is the
      // currently loaded one).
      context_window: model.context_window,
      allocated_context_window: model.allocated_context_window,
      metadata,
      rawMetadata: model.model_metadata,
    };
  };

  const transformLocal = (model) => {
    const metadata = parseMetadata(model.model_metadata);
    return {
      id: model.id,
      name: model.name,
      size: metadata.size || unknown,
      // A row downloaded from the search has no "Parameters:" line: its
      // measured count, as its search card wrote it.
      parameters: metadata.parameters || paramCountLabel(model.param_size) || unknown,
      // Measured size in billions; the very-small-model note (#381) reads it
      // before falling back to the metadata string above.
      param_size: model.param_size,
      quantized: model.quantized,
      // Measured download size when the backend has one (#387); the size
      // line is formatted at render time from these fields.
      artifact_size_bytes: model.artifact_size_bytes,
      lastUpdate: metadata.last_modified || unknown,
      publishedAt: model.published_at ?? null,
      isOnline: false,
      description: model.description,
      // Orphan-model UX (#225/#208): `link` ties a KB assistant to the base
      // model whose weights it uses; kb_id/is_attached_to_kb identify assistant
      // rows; weights_available === false marks an orphan (weights deleted).
      link: model.link,
      kb_id: model.kb_id ?? null,
      is_attached_to_kb: model.is_attached_to_kb === true,
      weights_available: model.weights_available,
      // An assistant on a cloud model (#901): where, and the provider's id for it.
      provider: model.provider ?? null,
      provider_model: model.provider_model ?? null,
      update: model.update,
      // Resolved sampling defaults (#388), read by the details modal.
      sampling_defaults: model.sampling_defaults,
      // Context windows: trained (a fact of the model) and allocated (what
      // the engine's loaded child runs with; null unless this model is the
      // currently loaded one).
      context_window: model.context_window,
      allocated_context_window: model.allocated_context_window,
      metadata,
      rawMetadata: model.model_metadata,
    };
  };

  // Stable fetcher for both models lists, reusable outside the mount effect
  // (e.g. to silently refresh a stale catalog after a failed download start, #167).
  // Each list is read on its own: one that fails leaves the other shown.
  const loadCatalog = useCallback(async () => {
    const read = async (path, what, apply) => {
      try {
        const response = await tracedFetch(`${API_BASE_URL}${path}`);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        apply(await response.json());
        return false;
      } catch (error) {
        log.error(`Failed to fetch ${what}`, error);
        return true;
      }
    };
    const local = await read("/llms/local", "the installed models", (rows) =>
      setLocalModels(rows.map(transformLocal))
    );
    fetchCloudModels().then(setCloudModels);
    const remote = await read("/llms/remote", "the model catalog", (rows) =>
      setRemoteModels(rows.map(transformRemote))
    );
    setFailedReads({ local, remote });
    modelsShownRef.current = true;
    setModelsLoading(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // The mount read starts with `modelsLoading` already true; a later refresh
  // raises it only while nothing has been shown yet.
  const refreshCatalog = useCallback(() => {
    if (!modelsShownRef.current) setModelsLoading(true);
    return loadCatalog();
  }, [loadCatalog]);
  useCatalogUpdate(refreshCatalog);
  const tryAgain = () => {
    setModelsLoading(true);
    loadCatalog();
  };

  useEffect(() => {
    const fetchHardwareEvaluation = async () => {
      try {
        const data = await apiClient.get("/hardware/app_startup");
        setHardwareInfo(transformAppStartupInfo(data));
      } catch (error) {
        // The hero and the recommendations depend on this answer.
        log.error("Failed to fetch the hardware evaluation", error);
        setHardwareInfo({
          backend_type: "unknown",
          error: t("landing:messages.hardwareEvaluationFailed"),
        });
      } finally {
        setLoading(false);
      }
    };

    // Richer hardware detail for the machine readout (chip, memory, GPU cores).
    const fetchMachineDetail = async () => {
      try {
        const response = await tracedFetch(`${API_BASE_URL}/hardware/detailed`);
        if (response.ok) {
          const data = await response.json();
          setMachineDetail(data.hardware || null);
        }
      } catch (error) {
        // The readout falls back to the summary: degraded.
        log.warn("Failed to fetch the hardware detail", error);
      }
    };

    fetchHardwareEvaluation();
    fetchMachineDetail();
    // loadCatalog sets state only once its requests have answered (the rule
    // does not see the await): nothing is set while the effect runs.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    loadCatalog();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loadCatalog]);

  const reloadLocalModels = async () => {
    if (!modelsShownRef.current) setModelsLoading(true);
    try {
      const res = await tracedFetch(`${API_BASE_URL}/llms/local`);
      if (res.ok) {
        const localData = await res.json();
        setLocalModels(localData.map(transformLocal));
        setFailedReads((failed) => ({ ...failed, local: false }));
      } else {
        setErrorMessage(t("landing:messages.fetchLocalModelsFailed"));
      }
    } catch (err) {
      setErrorMessage(t("landing:messages.fetchLocalModelsFailed"));
    } finally {
      modelsShownRef.current = true;
      setModelsLoading(false);
    }
  };

  // A completed download bumps the context's completionCount, whichever entry
  // point started it and even if this page mounted after the download began.
  // Refresh the installed lists on every tick so the models show up without a
  // manual reload — the per-download onComplete callback alone misses the cases
  // where the ref was overwritten or the registering page had unmounted (#205).
  useEffect(() => {
    if (!completionCount) {
      return;
    }
    // A reload raises the loading state only while nothing has been shown;
    // the list itself is set once the request answered.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    reloadLocalModels();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [completionCount]);

  const { recommended_param_min: min, recommended_param_max: max } = hardwareInfo ?? {};
  // Where models run: the graphics card's memory on the CUDA engine.
  const onGraphicsCard = machineDetail?.backend_type === "cuda" && machineDetail.vram_total_gb > 0;
  const totalGb = onGraphicsCard ? machineDetail.vram_total_gb : machineDetail?.total_memory_gb;
  const memoryGb = totalGb ? Math.round(totalGb) : null;
  // The heaviest weights that load here: the engine's own budget, else the
  // whole memory, which nothing exceeds.
  const heaviestGb = hardwareInfo?.largest_model_gb ?? memoryGb;
  const range = useMemo(() => (max ? { min, max, heaviestGb } : null), [min, max, heaviestGb]);

  // Catalog and search cards for models already on disk (#348). The local row
  // and the card are separate records joined only by the Hugging Face repo id
  // (modelRepoKeys), so nothing linked them before and an installed model kept
  // an enabled Download button in every browse section.
  const installedKeys = installedRepoKeys(localModels);
  const isInstalled = (model) => isInstalledIn(model, installedKeys);

  const recommendations = pickRecommendations(remoteModels, range, isInstalled);
  const moment = runnableFirst(
    latestReleases(remoteModels).filter((model) => !recommendations.includes(model)),
    range
  );

  // What an orphaned assistant can be re-bound to: the installed models that are
  // no assistant and whose weights are still on disk (#225), then those of the
  // cloud providers the picker shows.
  const rebindTargets = offeredModels([...localModels, ...cloudModels]).filter(
    (m) => !isKbAssistant(m)
  );

  const machine = {
    chip: machineDetail?.mlx_chip_model
      ? `Apple ${machineDetail.mlx_chip_model}`
      : machineDetail?.gpu_name || machineDetail?.cpu_model || t("landing:machine.fallbackChip"),
    backend: (hardwareInfo?.backend_type || "").toUpperCase(),
    memoryGb: machineDetail?.total_memory_gb ? Math.round(machineDetail.total_memory_gb) : null,
    gpuCores: machineDetail?.mlx_gpu_cores || null,
    bandwidth: machineDetail?.memory_bandwidth_gbs
      ? Math.round(machineDetail.memory_bandwidth_gbs)
      : null,
    // Only the CUDA hardware branch carries vram_total_gb; null everywhere else
    // so MachineReadout only renders the VRAM stat on NVIDIA machines (#202).
    vramGb: machineDetail?.vram_total_gb ? Math.round(machineDetail.vram_total_gb) : null,
    inferenceLabel: hardwareInfo?.global_inference_label,
    inferenceScore: hardwareInfo?.global_inference_score,
    range,
  };

  const handleDownload = (model) => {
    if (open) {
      const warning = downloadWarning(model, {
        range,
        memoryGb,
        graphicsCard: onGraphicsCard,
      });
      open(model, {
        warning: warning && { ...warning, alternative: recommendations[0]?.name },
        onComplete: async () => {
          await reloadLocalModels();
        },
        onError: () => {
          // A failed start means the page data may be stale (e.g. the catalog id
          // was deleted), so refresh silently and let the user re-click (#167).
          // The failure itself is shown by the download widget (#292): no
          // second dialog on top of it.
          refreshCatalog().catch(() => {});
        },
      });
    }
  };

  // A refused update: the row that offered it is out of date.
  const updateQuestion = useModelUpdateQuestion({
    onRefused: (sentence) => {
      setErrorMessage(sentence);
      reloadLocalModels();
    },
  });
  const updateOf = (model) =>
    updates.find(({ oldId, stage }) => oldId === model.id && !(stage && isUpdateOver(stage)));

  const handleInfo = (model) => setSelectedModelInfo(model);
  const handleChat = (model) => navigate(homeWithModelPath(model.name));
  const handleKnowledgeBase = (model) => navigate(knowledgeBaseWithModelPath(model.name));
  // Guarded base delete (#225): pre-check the dependents endpoint so the
  // confirmation dialog can list what the deletion orphans. Best-effort — if
  // the pre-check fails the plain dialog opens and the DELETE's 409 below
  // remains the safety net. The guard is keyed on actual dependency, never on
  // the shared weights link (#317): deleting a KB assistant is a direct 200
  // that frees nothing (the weights belong to its base), so assistants skip
  // the pre-check entirely and always get the plain confirm.
  const handleDelete = async (model) => {
    const dependents = await fetchDeleteDependents(model);
    setDeleteConfirmation({ show: true, model, dependents });
  };

  const confirmDelete = async () => {
    if (!deleteConfirmation.model) {
      return;
    }
    const modelToDelete = deleteConfirmation.model;
    // Confirming a dialog that listed dependents means "Delete anyway":
    // the base goes, its assistants stay (orphaned) and conversations are kept.
    const orphanDependents = Boolean(deleteConfirmation.dependents?.assistants?.length);
    setDeleteConfirmation({ show: false, model: null, dependents: null });
    try {
      const url = orphanDependents
        ? `${API_BASE_URL}/llms/${modelToDelete.id}?orphan_dependents=true`
        : `${API_BASE_URL}/llms/${modelToDelete.id}`;
      const response = await tracedFetch(url, {
        method: "DELETE",
      });
      if (response.ok) {
        setSuccessMessage(t("landing:messages.modelDeleted", { name: modelToDelete.name }));
        await reloadLocalModels();
      } else if (response.status === 409) {
        // Safety net: the pre-check missed dependents (raced or failed). The
        // 409 payload carries the same dependents shape — reopen the dialog
        // with it instead of surfacing an error.
        const detail = await readDeleteConflict(response);
        if (detail?.assistants?.length > 0) {
          setDeleteConfirmation({ show: true, model: modelToDelete, dependents: detail });
          return;
        }
        const updating = updateRefusalMessage(detail, modelToDelete.name);
        if (updating) {
          setErrorMessage(updating);
          return;
        }
        throw new Error(`Failed to delete model: ${response.status}`);
      } else {
        throw new Error(`Failed to delete model: ${response.status}`);
      }
    } catch (error) {
      log.error("Failed to delete model:", error);
      setErrorMessage(t("landing:messages.deleteModelFailed"));
    }
  };

  const cancelDelete = () => setDeleteConfirmation({ show: false, model: null, dependents: null });

  // Re-bind an orphaned KB assistant to another installed base model (#225):
  // POST rebind, then refresh so the card leaves its "weights missing" state.
  const handleRebind = async (assistant, target) => {
    try {
      const response = await tracedFetch(`${API_BASE_URL}/llms/${assistant.id}/rebind`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ new_base_llm_id: target.id }),
      });
      if (!response.ok) {
        const refused = await responseError(response);
        const updating = updateRefusalMessage(refused.payload, target.name);
        if (updating) {
          setErrorMessage(updating);
          return;
        }
        throw refused;
      }
      setSuccessMessage(
        t("landing:messages.assistantRebound", { assistant: assistant.name, target: target.name })
      );
      await reloadLocalModels();
    } catch (error) {
      log.error("Failed to rebind assistant:", error);
      setErrorMessage(t("landing:messages.rebindFailed"));
    }
  };
  let momentSection = null;
  if (failedReads.remote && remoteModels.length === 0) {
    momentSection = (
      <FailedRead message={t("landing:messages.catalogUnavailable")} onTryAgain={tryAgain} />
    );
  } else if (moment.length > 0) {
    momentSection = (
      <section data-testid="models-of-the-moment">
        <ModelGrid
          title={<h2 className="eyebrow">{t("landing:moment.eyebrow")}</h2>}
          description={t("landing:moment.description")}
          label={t("landing:moment.eyebrow")}
          models={moment}
          range={range}
          onDownload={handleDownload}
          onInfo={handleInfo}
          isInstalled={isInstalled}
        />
      </section>
    );
  }

  return (
    <div className="flex h-full">
      {/* Main explore panel */}
      <main
        data-testid="models-page"
        className="flex-1 bg-[var(--canvas)] relative custom-scroll overflow-auto"
      >
        <div className="mx-auto max-w-6xl px-8 py-8">
          <div className="models-column space-y-9">
            <MachineReadout machine={machine} loading={loading} />

            {!modelsLoading && failedReads.local && localModels.length === 0 && (
              <FailedRead
                message={t("landing:messages.installedUnavailable")}
                onTryAgain={tryAgain}
              />
            )}
            {localModels.length > 0 && (
              <section data-testid="installed-models">
                <div className="flex items-center justify-between mb-4">
                  <h2 className="eyebrow">{t("landing:installed.eyebrow")}</h2>
                  <button
                    type="button"
                    onClick={() => reloadLocalModels()}
                    title={t("landing:installed.refreshTitle")}
                    className="rounded text-[var(--ink-dim)] hover:text-[var(--ink)] transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60"
                  >
                    <RefreshCcw className="w-4 h-4" />
                  </button>
                </div>
                {/* About six rows, then it scrolls. */}
                <div
                  data-testid="installed-models-list"
                  className="flex flex-col gap-2.5 max-h-[540px] overflow-y-auto custom-scroll rounded-2xl"
                >
                  {localModels.map((model) => (
                    <InstalledModelRow
                      key={model.id}
                      model={model}
                      onChat={handleChat}
                      onInfo={handleInfo}
                      onKnowledgeBase={handleKnowledgeBase}
                      onDelete={handleDelete}
                      baseModelName={
                        isKbAssistant(model) ? findBaseModelName(model, localModels) : null
                      }
                      rebindTargets={rebindTargets}
                      updating={updateOf(model)}
                      asking={updateQuestion.asking}
                      downloadRunning={isDownloading}
                      onUpdate={updateQuestion.ask}
                      onRebind={handleRebind}
                    />
                  ))}
                </div>
              </section>
            )}

            {!modelsLoading && (
              <RecommendationCarousel
                models={recommendations}
                range={range}
                onDownload={handleDownload}
                onInfo={handleInfo}
              />
            )}

            <HuggingFaceSearchPanel
              range={range}
              domains={groupByCategory(remoteModels)}
              onDownload={handleDownload}
              onInfo={handleInfo}
              isInstalled={isInstalled}
            >
              {modelsLoading || loading ? (
                <p
                  data-testid="catalog-loading"
                  className="text-[var(--ink-dim)] text-xs py-10 text-center"
                >
                  {t("models:explore.buildingCatalogInline")}
                </p>
              ) : (
                momentSection
              )}
            </HuggingFaceSearchPanel>
          </div>
        </div>
      </main>

      <ModelInfoModal
        modelInfo={selectedModelInfo}
        isOpen={!!selectedModelInfo}
        onClose={() => setSelectedModelInfo(null)}
        onDownload={handleDownload}
        installed={!!selectedModelInfo && isInstalled(selectedModelInfo)}
      />
      {updateQuestion.question && (
        <UpdateModelModal
          {...updateQuestion.question}
          onConfirm={updateQuestion.confirm}
          onCancel={updateQuestion.dismiss}
        />
      )}
      <DeleteModelModal
        isOpen={deleteConfirmation.show}
        model={deleteConfirmation.model}
        dependents={deleteConfirmation.dependents}
        onConfirm={confirmDelete}
        onCancel={cancelDelete}
      />
      <MessageModal
        isOpen={!!successMessage}
        title={t("landing:messages.successTitle")}
        message={successMessage}
        type="success"
        onClose={() => setSuccessMessage("")}
      />
      <MessageModal
        isOpen={!!errorMessage}
        title={t("common:status.error")}
        message={errorMessage}
        type="error"
        onClose={() => setErrorMessage("")}
      />
    </div>
  );
}
