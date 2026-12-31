import React, { useEffect, useRef, useState, useCallback } from "react";
import { Link, useLocation, useNavigate, useSearchParams } from "react-router-dom";
import { Trans, useTranslation } from "react-i18next";
import { Ghost, Sparkles } from "lucide-react";
import QuestionInput from "../components/QuestionInput";
import { NEW_CONVERSATION_DRAFT_KEY, dropDraft } from "../shared/composerDrafts";
import { onNewConversationRequest } from "../shared/newConversation";
import HomeModelLine from "../components/HomeModelLine";
import FolderPicker from "../components/FolderPicker";
import WelcomeDialog from "../components/WelcomeDialog";
import CommandPopups from "../components/CommandPopups";
import ErrorModal from "../components/modals/ErrorModal";
import { API_BASE_URL } from "../config/api.js";
import apiClient, { tracedFetch } from "../services/api/client";
import { successorIn } from "../shared/modelSuccessors";
import { useDownloadModal } from "../contexts/DownloadModalContext";
import { createLogger } from "../utils/logger";
import { conversationPath, MODELS_PATH } from "../utils/routes";
import { greetingPeriod } from "../utils/greeting";
import { canAttachImages } from "../utils/modelCapabilities";
import { withCloudModels } from "../utils/cloudModels";
import { hasMissingWeights, isKbAssistant, offeredModels } from "../utils/modelWeights";
import { COMMAND_SCOPES, commandsFor, commandsOutside } from "../utils/slashCommands";
import { noteConversation } from "../shared/turns/cloudConversations";
import useConversationSettings, { DRAFT } from "../shared/hooks/useConversationSettings";
import CommandNotice from "../components/CommandNotice";
import { markEphemeral } from "../utils/ephemeralConversations";
import { send } from "../shared/turns/turnStore";
import { requestErrorText, responseError } from "../utils/apiErrors";
import { folderRefusalText } from "../utils/folders";

const log = createLogger("ChatPage");

// The slash commands the new-conversation page offers: they edit the draft
// the conversation is created from. /compact, /context and /export need a
// conversation: typed here, they send nothing and a notice says why (the "+"
// menu does not offer them here).
const COMMANDS = commandsFor(COMMAND_SCOPES.DRAFT);
const NEEDS_CONVERSATION = commandsOutside(COMMAND_SCOPES.DRAFT);
// What the model line's settings icon runs: the settings window; its effort,
// the effort popup.
const CONFIG_COMMAND = { name: "config", arg: null };
const EFFORT_COMMAND = { name: "effort", arg: null };
// Where the composer's "+" menu opens here: below the message box.
const PLUS_MENU_PLACEMENT = "below";

/**
 * The home page, where the app opens: a new conversation. A greeting by the
 * time of day, the composer, and under it the model line (`HomeModelLine`):
 * the conversation is created with the first message sent. The ghost icon at
 * the top right makes it ephemeral (#428). With no model to chat with, the
 * composer is disabled and one line leads to the Models page; on a first
 * launch the welcome dialog opens over it.
 */
export default function ChatPage() {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const location = useLocation();
  const { completionCount } = useDownloadModal();

  const [models, setModels] = useState([]);
  // The first answer of the models came: before it, "no model" is not known.
  const [modelsLoaded, setModelsLoaded] = useState(false);
  const [selectedId, setSelectedId] = useState(null);
  // The URL parameters whose model is picked, or which a pick of the user's
  // overrides.
  const [settledParams, setSettledParams] = useState(null);
  const [errorMessage, setErrorMessage] = useState("");
  // The ephemeral switch (#428, the ghost icon), off by default: set before
  // the first message, it creates a conversation that is deleted when the
  // user leaves it.
  const [ephemeral, setEphemeral] = useState(false);
  // The folder the conversation works in (#541), or null: a free one. Fixed
  // once the conversation is created.
  const [folder, setFolder] = useState(null);
  // Read once per visit: the greeting does not change under the user's eyes.
  const [period] = useState(() => greetingPeriod());

  // The draft the conversation is created from (#609): the picked model's
  // resolved defaults, and what the user set through /config (the settings
  // window) and /effort. Only what the user set is sent at creation; the
  // backend resolves the rest for the model.
  const draft = useConversationSettings(DRAFT);
  const { selectModel, ready, createPayload } = draft;
  // The command being run (its popup is open), or null.
  const [openCommand, setOpenCommand] = useState(null);
  // Why a command typed here did nothing, or null; first, the notice a
  // conversation page handed over when it sent the user here (a /compact
  // that found its conversation deleted).
  const [commandNotice, setCommandNotice] = useState(() => location.state?.notice ?? null);
  // How many times the page started over (the sidebar's New conversation
  // while it is shown): the composer is mounted again, empty and focused.
  const [restarts, setRestarts] = useState(0);
  useEffect(
    () =>
      onNewConversationRequest(() => {
        dropDraft(NEW_CONVERSATION_DRAFT_KEY);
        setEphemeral(false);
        setFolder(null);
        setCommandNotice(null);
        setRestarts((n) => n + 1);
      }),
    []
  );
  // Read once: the history entry forgets it, so a reload of the window
  // (which keeps the entry's state) never shows it again.
  const handedOverNotice = Boolean(location.state?.notice);
  useEffect(() => {
    if (handedOverNotice) {
      navigate(`${location.pathname}${location.search}`, { replace: true, state: null });
    }
  }, [handedOverNotice, location.pathname, location.search, navigate]);
  const runCommand = (command) => {
    setCommandNotice(null);
    setOpenCommand(command);
  };
  // The header's picker and the Model popup pick through the same path.
  const pickModel = (model) => {
    setSettledParams(searchParams);
    setSelectedId(model.id);
  };
  const explainUnavailable = (command) =>
    setCommandNotice({
      tone: "info",
      text: t("chat:commands.needsConversation", { command: `/${command.name}` }),
    });

  const fetchModels = useCallback(() => {
    withCloudModels(apiClient.get("/llms/local"))
      .then((data) => {
        // An empty list is an answer too: the last models are gone.
        if (Array.isArray(data)) {
          setModels(data);
          setModelsLoaded(true);
          // Keep the user's current selection on refreshes while it is still
          // selectable; otherwise default to the first model whose weights
          // are on disk. An orphaned KB assistant (weights_available === false,
          // #376) is listed but never auto-selected: a turn on it can only
          // fail. With nothing selectable the selection stays empty and the
          // composer disabled. A model an update replaced hands its place to
          // the new one.
          setSelectedId((prev) => {
            const offered = offeredModels(data);
            const current =
              offered.find((m) => m.id === prev) ?? successorIn(offered, { id: prev });
            return (current ?? offered[0])?.id ?? null;
          });
        }
      })
      .catch((err) => {
        log.error("Failed to fetch the local models", err);
        setErrorMessage(t("chat:errors.loadModels", { error: requestErrorText(err) }));
      });
  }, [t]);

  useEffect(() => {
    fetchModels();
  }, [fetchModels]);

  // A completed download bumps the context's completionCount, whichever entry
  // point started it. Refresh the model list on every tick so a user sitting
  // on Chat during a download gets the composer without navigating away and
  // back (#303) — same pattern as LandingPage (#205).
  useEffect(() => {
    if (!completionCount) {
      return;
    }
    fetchModels();
  }, [completionCount, fetchModels]);

  // Preselect the model referenced by the ?model= URL parameter (#223).
  // Producers pass either the numeric id or the exact name; the id from the
  // backend is a number while the URL value is a string, so compare through
  // String(). Match the id first, then the decoded name, then the model an
  // update replaced it with. An unknown reference
  // keeps the default selection (first local model).
  const modelParam = searchParams.get("model");
  const modelFromParam =
    modelParam && models.length > 0
      ? (models.find((model) => String(model.id) === modelParam) ??
        models.find((model) => model.name === modelParam) ??
        successorIn(models, { id: Number(modelParam) }) ??
        successorIn(models, { name: modelParam }))
      : undefined;
  const modelFromParamUsable = modelFromParam && !hasMissingWeights(modelFromParam);

  // Applied while rendering, so the pick shows without an extra committed
  // render, and once per reference: as soon as the models list holds it (it may
  // arrive later, #211), never again on a later list, which would undo the pick
  // the user made since.
  if (modelFromParamUsable && settledParams !== searchParams) {
    setSettledParams(searchParams);
    setSelectedId(modelFromParam.id);
  }

  const refetchedForParamRef = useRef(null);
  useEffect(() => {
    if (!modelParam || !modelsLoaded) return;

    if (modelFromParam && !modelFromParamUsable) {
      // A deep link to an orphaned assistant (#376) keeps the default pick.
      log.warn("Model from URL parameter has no weights on disk:", modelParam);
    } else if (modelFromParam) {
      log.log("Setting model from URL parameter:", modelFromParam);
    } else if (refetchedForParamRef.current !== modelParam) {
      // A model installed while this page was open (a deep link right after
      // a download): the list is read again, once for this reference.
      refetchedForParamRef.current = modelParam;
      fetchModels();
    } else {
      log.warn("Model not found for URL parameter:", modelParam);
    }
    // The inputs of the lookup are the trigger: the URL parameter and the models list.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [searchParams, models]);

  const llm = models.find((m) => m.id === selectedId);
  // Installed, but none can answer. When every entry is a KB assistant, their
  // base model was deleted (a plain model that lost its folder is not that
  // story, so it gets the no-models text).
  const nothingOffered = offeredModels(models).length === 0;
  const onlyOrphans = models.length > 0 && nothingOffered && models.every(isKbAssistant);

  // The draft follows the picked model: its defaults are read, and a switch
  // brings the new model's values (the /model rule).
  useEffect(() => {
    if (llm) selectModel(llm);
  }, [llm, selectModel]);

  const handleAsk = useCallback(
    async (question, images = [], imagePaths = [], attachmentPaths = []) => {
      if (!llm || hasMissingWeights(llm)) {
        log.error("Selected model not found or has no weights on disk");
        return;
      }
      try {
        // 1. Create the conversation from the draft: the model and the values
        // the user set; the backend resolves every other one for the model.
        // A model picked just before sending: its defaults first decide what
        // the user set that still holds.
        await ready();
        const res = await tracedFetch(`${API_BASE_URL}/conversations/`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            ...createPayload(),
            ...(ephemeral ? { ephemeral: true } : {}),
            ...(folder ? { folder_path: folder.path } : {}),
          }),
        });
        if (!res.ok) {
          // A folder that moved since it was picked says so.
          const refused = await responseError(res);
          throw new Error(
            refused.reason ? folderRefusalText(refused) : t("chat:errors.createConversation")
          );
        }
        const conversation = await res.json();
        noteConversation(conversation);
        // Leaving it deletes it (EphemeralConversationGuard).
        if (conversation.ephemeral) markEphemeral(conversation.id);

        // 2. Hand the first turn to the session store — it runs on the values
        // the conversation was created with, titles it first, and keeps
        // running wherever the user goes — then show the conversation.
        send(String(conversation.id), {
          question,
          images,
          imagePaths,
          attachments: attachmentPaths,
          // A just-created conversation has no rows: every persisted row is
          // the turn's own.
          baselineRowId: 0,
        });
        navigate(conversationPath(conversation.id));
      } catch (err) {
        log.error("Failed to start conversation:", err);
        setErrorMessage(t("chat:errors.startConversation", { error: requestErrorText(err) }));
      }
    },
    [llm, navigate, ready, createPayload, ephemeral, folder, t]
  );

  const greeting = t(`chat:home.greeting.${period}`);
  return (
    <main
      data-testid="home-page"
      className="h-full flex-1 bg-[#071b18] flex flex-col items-center justify-center relative overflow-y-auto py-12 px-8"
    >
      {/* The ephemeral switch (#428): a private-browsing ghost, green while on. */}
      <button
        type="button"
        data-testid="home-ephemeral-toggle"
        aria-pressed={ephemeral}
        aria-label={t("chat:ephemeral.toggle")}
        title={t("chat:ephemeral.toggleHint")}
        onClick={() => setEphemeral((on) => !on)}
        className={[
          "absolute top-5 right-5 inline-flex items-center justify-center w-10 h-10 rounded-xl border transition",
          "focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60",
          ephemeral
            ? "border-emerald-400/60 bg-emerald-500/15 text-emerald-300"
            : "border-transparent text-gray-400 hover:text-gray-200 hover:bg-white/5",
        ].join(" ")}
      >
        <Ghost aria-hidden className="w-5 h-5" />
      </button>

      {/* The greeting takes the page's width, not the composer's column: it is
          longer than the column, and stays on one line whenever it fits. */}
      <h1
        data-testid="home-greeting"
        data-period={period}
        className="text-center text-balance text-3xl md:text-4xl font-semibold tracking-tight text-[#F2F7F4]"
      >
        <Sparkles aria-hidden className="mr-3 inline-block w-8 h-8 align-middle text-emerald-400" />
        {greeting}
      </h1>

      <div className="w-[700px] max-w-full">
        {ephemeral && (
          <p data-testid="home-ephemeral-notice" className="mt-3 text-center text-sm text-gray-400">
            {t("chat:home.ephemeralNotice")}
          </p>
        )}

        <div className="mt-8">
          <CommandNotice notice={commandNotice} onDismiss={() => setCommandNotice(null)} />
          <QuestionInput
            key={restarts}
            autoFocus={restarts > 0}
            draftKey={NEW_CONVERSATION_DRAFT_KEY}
            onSend={handleAsk}
            disabled={!llm}
            placeholder={
              llm?.provider
                ? t("chat:cloud.composer", { model: llm.name, provider: llm.provider.name })
                : t("chat:composer.placeholderNew")
            }
            // The home page's "+" menu opens below the message box.
            plusMenuPlacement={PLUS_MENU_PLACEMENT}
            canAttachImages={canAttachImages(llm)}
            commands={COMMANDS}
            onCommand={runCommand}
            unavailableCommands={NEEDS_CONVERSATION}
            onUnavailableCommand={explainUnavailable}
          />
        </div>

        {/* Nothing to chat with: no model at all, or only orphaned
            assistants. One line leads to the Models page. */}
        {modelsLoaded && nothingOffered ? (
          <div data-testid="home-no-model" className="mt-4 text-center text-sm text-gray-300">
            <p>
              <Trans
                i18nKey={onlyOrphans ? "chat:home.orphans" : "chat:home.noModel"}
                components={{
                  models: (
                    <Link
                      to={MODELS_PATH}
                      data-testid="home-choose-model"
                      className="text-emerald-300 underline underline-offset-2 hover:text-emerald-200"
                    />
                  ),
                }}
              />
            </p>
            {onlyOrphans && (
              <p className="mt-2 text-xs text-gray-400">{t("chat:empty.orphansBody")}</p>
            )}
          </div>
        ) : (
          modelsLoaded && (
            <HomeModelLine
              modelName={llm?.name ?? ""}
              provider={llm?.provider ?? null}
              attention={!llm}
              models={models}
              currentModelId={llm?.id ?? null}
              onPickModel={pickModel}
              effort={draft.values.reasoning_effort}
              onOpenEffort={() => runCommand(EFFORT_COMMAND)}
              onOpenSettings={() => runCommand(CONFIG_COMMAND)}
              leading={<FolderPicker key={restarts} value={folder} onChange={setFolder} />}
            />
          )
        )}
      </div>

      {/* A first launch: the welcome dialog, over the home page while no
          model is installed. */}
      <WelcomeDialog active={modelsLoaded && nothingOffered} />

      <ErrorModal errorMessage={errorMessage} onClose={() => setErrorMessage("")} />

      {/* The popup of the command being run (/config, /effort, /model). */}
      <CommandPopups
        command={openCommand}
        onClose={() => setOpenCommand(null)}
        onCommand={runCommand}
        settings={draft}
        model={llm}
        models={models}
        onPickModel={pickModel}
        modelAttention={!llm}
        // The settings window's Unload button reads the loaded model again
        // when the draft's model changes.
        unloadRefreshKey={llm?.id}
        ephemeral={ephemeral}
      />
    </main>
  );
}
