import React, { useState, useEffect, useCallback } from "react";
import { HashRouter as Router, Routes, Route, Navigate } from "react-router-dom";
import LandingPage from "./pages/LandingPage";
import ChatPage from "./pages/ChatPage";
import ConversationPage from "./pages/ConversationPage";
import ArenaPage from "./pages/ArenaPage";
import KnowledgeBasePage from "./pages/KnowledgeBasePage";
import SettingsPage from "./pages/SettingsPage";
import DiagnosticsPage from "./pages/DiagnosticsPage";
import { DownloadModalProvider } from "./contexts/DownloadModalContext";
import { KnowledgeBaseProvider } from "./contexts/KnowledgeBaseContext";
import LoadingScreen from "./components/LoadingScreen";
import BackendErrorScreen from "./components/BackendErrorScreen";
import UpdateBanner from "./components/UpdateBanner";
import UpdateNoticeDialog from "./components/modals/UpdateNoticeDialog";
import EngineFailureModal from "./components/modals/EngineFailureModal";
import InteractionLogger from "./components/InteractionLogger";
import AppLayout from "./components/AppLayout";
import EphemeralConversationGuard from "./components/EphemeralConversationGuard";
import AttentionBridge from "./components/AttentionBridge";
import { apiClient } from "./services/api/client";
import { setBackendPort } from "./config/api";
import { syncLanguageWithBackend } from "./i18n/sync";
import { syncUpdatePreferencesWithMain } from "./utils/autoUpdate";
import { markBackendStopping, resetBackendStopping } from "./utils/backendStopping";
import { syncSystemNotificationsWithMain } from "./utils/systemNotifications";
import { loadUpdateNotice, markVersionSeen } from "./utils/updateNotice";
import {
  describeBackendError,
  isStartupError,
  isBackendReady as isReadyEvent,
} from "./utils/backendStatus";
import { isEngineNotice } from "./utils/engineNotice";
import { settleQueuedMessages } from "./shared/turns/queueSettle";
import { reopenArenaAfterRestart } from "./shared/turns/arenaStore";
import { holdForBackendRestart, resumeAfterBackendRestart } from "./shared/turns/turnStore";
import { createLogger } from "./utils/logger";
import {
  ARENA_PATH,
  CONVERSATION_ROUTE,
  DIAGNOSTICS_PATH,
  HOME_PATH,
  KNOWLEDGE_BASE_PATH,
  MODELS_PATH,
  SETTINGS_PATH,
} from "./utils/routes";

const log = createLogger("App");

// Fallback only (no Electron preload, e.g. a browser/e2e context): poll /health
// and give up after this long. In the real app, readiness is event-driven —
// main.js waits patiently for the backend and never kills it for being slow.
const FALLBACK_HEALTH_TIMEOUT_MS = 90000;

export default function App() {
  const [isBackendReady, setIsBackendReady] = useState(false);
  const [backendError, setBackendError] = useState(null);
  const [phase, setPhase] = useState(null);
  const [firstRun, setFirstRun] = useState(false);
  const [retryNonce, setRetryNonce] = useState(0);
  // The backend's CUDA pre-flight found a graphics card it cannot drive. This
  // is NOT a startup failure — the app is fine, the first message would not be
  // — so it is held here and shown over the real UI once the app is past
  // `ready`, never on the loader and never on the error screen.
  const [engineNotice, setEngineNotice] = useState(null);
  // "Updated to X.Y.Z" (#572): decided once the backend answers, recorded as
  // seen when dismissed.
  const [updateNotice, setUpdateNotice] = useState(null);
  // The previous page's queued messages are back in their conversations.
  const [queueSettled, setQueueSettled] = useState(false);

  useEffect(() => {
    let cancelled = false;
    const bridge = window.backendAPI;

    // Real app: trust the main process, which owns the backend, knows the
    // resolved port, waits for `ready`, and confirms health. We react to its
    // forwarded events and also query getInfo() to cover the race where
    // readiness happened before this listener attached.
    if (bridge?.onBackendEvent) {
      const unsubscribe = bridge.onBackendEvent((evt) => {
        if (cancelled) return;
        if (isStartupError(evt)) {
          // The main process wrote the ERROR record for this event (it owns
          // the backend's lifecycle); this side only notes the screen change.
          log.info("Backend startup error received; showing the error screen", evt);
          setBackendError(describeBackendError(evt));
          return;
        }
        if (isEngineNotice(evt)) {
          log.warn("Engine notice from the backend", evt);
          setEngineNotice(evt);
          return;
        }
        if (evt?.port) setBackendPort(evt.port);
        if (evt?.event === "starting") {
          setFirstRun(!!evt.first_run);
          // A new backend starts: whatever main was waiting for is over.
          setPhase(null);
        }
        if (evt?.event === "phase") setPhase(evt.phase);
        if (evt?.event === "backend_stopping") {
          // Main stops the backend for good (a quit, Clear All Data, #817):
          // nothing more is sent, the answer it ends is no failure, and a
          // request it leaves unanswered is no error.
          markBackendStopping();
          holdForBackendRestart();
          return;
        }
        if (isReadyEvent(evt)) {
          log.log("Backend is ready");
          // A respawn main made on its own came up after an error was shown:
          // the error is over.
          setBackendError(null);
          setIsBackendReady(true);
          // A backend that serves is not stopping: its failures count again.
          resetBackendStopping();
          // A restart under this window (the engine switch) held the
          // conversations' queue: it goes on now. The Arena's sides went with
          // the backend that held them: they start over first.
          reopenArenaAfterRestart();
          resumeAfterBackendRestart();
        }
      });

      bridge
        .getInfo?.()
        .then((info) => {
          if (cancelled || !info) return;
          if (info.port) setBackendPort(info.port);
          if (info.ready) setIsBackendReady(true);
        })
        .catch((error) => {
          // The events still arrive; only the catch-up read is lost.
          log.warn("Could not read the backend state from the main process", error);
        });

      return () => {
        cancelled = true;
        if (typeof unsubscribe === "function") unsubscribe();
      };
    }

    // Fallback (no preload bridge): poll /health directly.
    let timer = null;
    const start = Date.now();
    const timeoutMs = Number(window.__ERUDI_BACKEND_TIMEOUT_MS__) || FALLBACK_HEALTH_TIMEOUT_MS;
    const poll = async () => {
      if (cancelled) return;
      try {
        await apiClient.get("/health/");
        if (!cancelled) setIsBackendReady(true);
      } catch (error) {
        if (cancelled) return;
        if (Date.now() - start >= timeoutMs) {
          setBackendError((prev) => prev || describeBackendError({ code: "BACKEND_UNREACHABLE" }));
          return;
        }
        timer = setTimeout(poll, 2000);
      }
    };
    poll();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [retryNonce]);

  // Once the backend answers, the queued messages a previous page left (the
  // window reloaded, the app quit or was killed) are put back in their
  // conversations before any page reads one or sends anything. Once per page
  // load: a backend restarted while the window stays open leaves this page's
  // queue alone (shared/turns/queueSettle.js).
  useEffect(() => {
    if (!isBackendReady) return undefined;
    let cancelled = false;
    settleQueuedMessages().then(() => {
      if (!cancelled) setQueueSettled(true);
    });
    return () => {
      cancelled = true;
    };
  }, [isBackendReady]);

  // Once the backend answers, reconcile the boot language (local mirror or
  // OS locale) with the persisted user setting (#385), hand the persisted
  // update switches to the main process, which holds every update check until
  // it hears them (#563), hand it the System notifications switch, and decide whether this launch is the first of a
  // new version (#572).
  useEffect(() => {
    if (!isBackendReady) return undefined;
    let cancelled = false;
    syncLanguageWithBackend(apiClient);
    syncUpdatePreferencesWithMain(apiClient);
    syncSystemNotificationsWithMain(apiClient);
    loadUpdateNotice(apiClient).then((notice) => {
      if (!cancelled) setUpdateNotice(notice);
    });
    return () => {
      cancelled = true;
    };
  }, [isBackendReady]);

  const handleUpdateNoticeDismiss = useCallback(() => {
    setUpdateNotice(null);
    markVersionSeen();
  }, []);

  const handleRetry = useCallback(() => {
    setBackendError(null);
    setIsBackendReady(false);
    setPhase(null);
    // Actually re-spawn the backend (not just re-poll) when the bridge exists.
    // The conversations' queue holds until it is ready.
    if (window.backendAPI?.restartBackend) {
      holdForBackendRestart();
      window.backendAPI.restartBackend().catch((error) => {
        log.error("The backend restart the user asked for did not happen", error);
        resumeAfterBackendRestart();
      });
    }
    setRetryNonce((n) => n + 1);
  }, []);

  const handleQuit = useCallback(() => {
    window.close();
  }, []);

  if (backendError) {
    return <BackendErrorScreen error={backendError} onRetry={handleRetry} onQuit={handleQuit} />;
  }

  if (!isBackendReady || !queueSettled) {
    return <LoadingScreen phase={phase} firstRun={firstRun} />;
  }

  return (
    <DownloadModalProvider>
      <KnowledgeBaseProvider>
        <UpdateBanner />
        {/* Dismissing persists nothing: the condition is real and still there
            next launch, so the notice is expected to come back. */}
        <EngineFailureModal notice={engineNotice} onDismiss={() => setEngineNotice(null)} />
        <UpdateNoticeDialog notice={updateNotice} onDismiss={handleUpdateNoticeDismiss} />
        <Router>
          {/* Mounted-once UI interaction tracer (needs the Router for useLocation). */}
          <InteractionLogger />
          {/* Deletes an ephemeral conversation when the route leaves it (#428). */}
          <EphemeralConversationGuard />
          {/* System notifications and OS badges of answers that end out of
              sight; opens the page a notification click asks for. */}
          <AttentionBridge />
          <Routes>
            <Route element={<AppLayout />}>
              {/* The app opens on the home page, and every unknown route leads there. */}
              <Route path="/" element={<Navigate to={HOME_PATH} replace />} />
              <Route path="/erudi" element={<Navigate to={HOME_PATH} replace />} />
              <Route path="*" element={<Navigate to={HOME_PATH} replace />} />
              <Route path={HOME_PATH} element={<ChatPage />} />
              <Route path={MODELS_PATH} element={<LandingPage />} />
              <Route path={CONVERSATION_ROUTE} element={<ConversationPage />} />
              <Route path={ARENA_PATH} element={<ArenaPage />} />
              <Route path={KNOWLEDGE_BASE_PATH} element={<KnowledgeBasePage />} />
              <Route path={SETTINGS_PATH} element={<SettingsPage />} />
              <Route path={DIAGNOSTICS_PATH} element={<DiagnosticsPage />} />
            </Route>
          </Routes>
        </Router>
      </KnowledgeBaseProvider>
    </DownloadModalProvider>
  );
}
