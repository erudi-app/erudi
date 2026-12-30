import React, { useCallback, useEffect, useRef, useState } from "react";
import PropTypes from "prop-types";
import {
  BookOpen,
  Brain,
  Bug,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  Settings,
  SquarePen,
  Swords,
} from "lucide-react";
import { Link, matchPath, useLocation, useNavigate } from "react-router-dom";
import { useTranslation } from "react-i18next";
import ConnectionStatus from "./ConnectionStatus";
import RecentConversations from "./RecentConversations";
import logoErudi from "../assets/images/logos/logoerudifinal.png";
import { useDownloadModal } from "../contexts/DownloadModalContext";
import {
  ARENA_PATH,
  CONVERSATION_ROUTE,
  DIAGNOSTICS_PATH,
  HOME_PATH,
  KNOWLEDGE_BASE_PATH,
  MODELS_PATH,
  SETTINGS_PATH,
} from "../utils/routes";
import { searchShortcutLabel } from "../utils/shortcuts";
import { requestErrorText } from "../utils/apiErrors";
import { createLogger } from "../utils/logger";
import useBugCounter from "../shared/hooks/useBugCounter";
import { useArenaStatus } from "../shared/turns/useArena";
import useTurnStatuses from "../shared/turns/useTurnStatuses";
import { useBackendReadyCount } from "../shared/hooks/useBackendReadyCount";
import { requestNewConversation } from "../shared/newConversation";
import {
  refreshConversations,
  removeFromList,
  renameInList,
  useConversationList,
} from "../shared/conversationList";

const log = createLogger("Sidebar");

// Whether the sidebar is folded to its icons, kept across launches.
export const COLLAPSED_STORAGE_KEY = "erudi.sidebarCollapsed";

// The Arena entry says a comparison ended out of sight, with the
// conversations' vocabulary (RecentConversations' row dots): ready (a solid
// emerald dot) or failed (a solid red dot), until the Arena is opened, or that
// a panel waits for the user's approval (an amber dot).
const ARENA_INDICATORS = {
  approval: { labelKey: "chat:history.badge.approval", className: "bg-amber-400" },
  "done-unseen": { labelKey: "chat:history.badge.ready", className: "bg-emerald-400" },
  "error-unseen": { labelKey: "chat:history.badge.failed", className: "bg-red-400" },
};

// The sidebar's destinations: the page, its icon, its name, its test id.
const NEW_CONVERSATION_ENTRY = {
  to: HOME_PATH,
  icon: SquarePen,
  textKey: "common:nav.newConversation",
  testId: "sidebar-new-conversation",
};
const MODELS_ENTRY = {
  to: MODELS_PATH,
  icon: Brain,
  textKey: "common:nav.models",
  testId: "sidebar-models",
};
const KNOWLEDGE_BASE_ENTRY = {
  to: KNOWLEDGE_BASE_PATH,
  icon: BookOpen,
  textKey: "common:nav.knowledgeBase",
  testId: "sidebar-knowledge-base",
};
const ARENA_ENTRY = {
  to: ARENA_PATH,
  icon: Swords,
  textKey: "common:nav.arena",
  testId: "sidebar-arena",
};
const SETTINGS_ENTRY = {
  to: SETTINGS_PATH,
  icon: Settings,
  textKey: "common:nav.settings",
  testId: "sidebar-settings",
};

// A conversation's turn is on its way in these statuses; when one leaves them
// the turn has ended (answered, failed, stopped), and its title and its place
// in the list may have changed.
const LIVE_TURN = new Set(["waiting", "loading-model", "streaming"]);

const FOCUS_RING = "focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/60";

const readCollapsed = () => {
  try {
    return window.localStorage.getItem(COLLAPSED_STORAGE_KEY) === "true";
  } catch {
    // No storage (a locked-down profile): the sidebar opens unfolded.
    return false;
  }
};

/**
 * The one sidebar of every page: the logo and the fold button, New
 * conversation, Search (the palette, also ⌘K / Ctrl+K), the Models, Knowledge
 * bases and Arena pages, "Recents" (the conversations, `RecentConversations`),
 * then Settings, Report a bug and the connection status at the bottom. Folded,
 * it keeps the icons and hides the conversations.
 */
export default function Sidebar({ onOpenSearch }) {
  const { t } = useTranslation();
  const location = useLocation();
  const navigate = useNavigate();
  const { isDownloading, completionCount } = useDownloadModal();
  const { count: bugCount, label: bugBadgeLabel } = useBugCounter();
  const arenaIndicator = ARENA_INDICATORS[useArenaStatus()];
  const { items, loaded } = useConversationList();
  const [collapsed, setCollapsed] = useState(readCollapsed);
  const [loadError, setLoadError] = useState(null);

  const toggleCollapsed = () => {
    setCollapsed((was) => {
      const next = !was;
      try {
        window.localStorage.setItem(COLLAPSED_STORAGE_KEY, String(next));
      } catch {
        // Not kept across launches: the fold still applies now.
      }
      return next;
    });
  };

  const openConversationId = matchPath(CONVERSATION_ROUTE, location.pathname)?.params.id ?? null;

  // The list is read on the changes that move it, not on every page change:
  // at mount, when a turn ends (a first answer's title, the new order), when
  // the page shows a conversation the list does not hold (one just created),
  // when a restarted backend is ready again, and when the installed models
  // change (an update refuses the approval cards of the conversations it
  // moves). A failed read keeps the list
  // on screen and says so under "Recents".
  const read = useCallback(() => {
    refreshConversations()
      .then(() => setLoadError(null))
      .catch((err) => {
        log.error("Failed to fetch conversations", err);
        setLoadError(t("chat:errors.loadConversations", { error: requestErrorText(err) }));
      });
  }, [t]);

  const backendReady = useBackendReadyCount();
  useEffect(() => {
    read();
  }, [read, backendReady, completionCount]);

  const turnStatuses = useTurnStatuses();
  const liveTurnsRef = useRef(new Set());
  useEffect(() => {
    const live = new Set();
    turnStatuses.forEach((entry, id) => {
      if (LIVE_TURN.has(entry?.status)) live.add(id);
    });
    const ended = [...liveTurnsRef.current].some((id) => !live.has(id));
    liveTurnsRef.current = live;
    if (ended) read();
  }, [turnStatuses, read]);

  // What the list held when the page changed (before any read, the mount's
  // read covers it).
  const listRef = useRef({ items, loaded });
  useEffect(() => {
    listRef.current = { items, loaded };
  }, [items, loaded]);
  useEffect(() => {
    const list = listRef.current;
    if (openConversationId === null || !list.loaded) return;
    if (!list.items.some((c) => String(c.id) === String(openConversationId))) read();
  }, [openConversationId, read]);

  // The Recents refresh button: its failure is shown by the list itself.
  const refreshNow = useCallback(async () => {
    await refreshConversations();
    setLoadError(null);
  }, []);

  const handleDeleted = (id) => {
    removeFromList(id);
    // The conversation on screen is gone: the home page takes its place.
    if (openConversationId !== null && String(id) === String(openConversationId)) {
      navigate(HOME_PATH);
    }
  };

  const isActive = (path) => location.pathname === path;
  const entryClass = (active) =>
    [
      "flex items-center gap-3 rounded-lg text-sm transition-colors",
      collapsed ? "justify-center w-10 h-10 mx-auto" : "px-3 py-2",
      active ? "bg-white/10 text-white" : "text-gray-300 hover:bg-white/5 hover:text-white",
      FOCUS_RING,
    ].join(" ");
  const iconClass = (active) => `w-[18px] h-[18px] shrink-0 ${active ? "text-emerald-400" : ""}`;
  const label = (text) => (collapsed ? <span className="sr-only">{text}</span> : text);
  // Folded, the label is the entry's tooltip.
  const tip = (text) => (collapsed ? text : undefined);

  const navEntry = ({ to, icon: Icon, textKey, testId }, badge = null, onActiveClick = null) => {
    const text = t(textKey);
    const active = isActive(to);
    return (
      <Link
        to={to}
        onClick={
          active && onActiveClick
            ? (event) => {
                event.preventDefault();
                onActiveClick();
              }
            : undefined
        }
        data-testid={testId}
        aria-current={active ? "page" : undefined}
        title={tip(text)}
        className={entryClass(active)}
      >
        <span className="relative inline-flex">
          <Icon aria-hidden className={iconClass(active)} />
          {badge}
        </span>
        {label(text)}
      </Link>
    );
  };

  const bugLabel =
    bugCount > 0
      ? t("common:nav.reportBugWithCount", { count: bugCount })
      : t("common:nav.reportBug");

  return (
    <nav
      data-testid="sidebar"
      data-collapsed={collapsed ? "true" : "false"}
      aria-label={t("common:nav.label")}
      className={`${
        collapsed ? "w-16" : "w-64"
      } shrink-0 h-full bg-[#272727] text-white flex flex-col transition-[width] duration-200`}
    >
      {/* The logo (home) and the fold button. */}
      <div
        className={`flex items-center pt-4 pb-3 ${
          collapsed ? "flex-col gap-3" : "justify-between px-4"
        }`}
      >
        <Link to={HOME_PATH} aria-label={t("common:nav.home")} className={`rounded ${FOCUS_RING}`}>
          <img
            src={logoErudi}
            alt="Erudi"
            className={collapsed ? "h-6 w-auto" : "h-8 w-auto"}
            onError={(e) => log.warn("Failed to load the logo", e.target.src)}
          />
        </Link>
        <button
          type="button"
          data-testid="sidebar-collapse"
          aria-expanded={!collapsed}
          aria-label={collapsed ? t("common:nav.expandSidebar") : t("common:nav.collapseSidebar")}
          title={collapsed ? t("common:nav.expandSidebar") : t("common:nav.collapseSidebar")}
          onClick={toggleCollapsed}
          className={`rounded p-1 text-gray-400 hover:text-white hover:bg-white/5 ${FOCUS_RING}`}
        >
          {collapsed ? (
            <PanelLeftOpen aria-hidden className="w-5 h-5" />
          ) : (
            <PanelLeftClose aria-hidden className="w-5 h-5" />
          )}
        </button>
      </div>

      <div className={`flex flex-col gap-1 ${collapsed ? "px-0" : "px-3"}`}>
        {/* On the home page it starts the new conversation over in place. */}
        {navEntry(NEW_CONVERSATION_ENTRY, null, requestNewConversation)}
        <button
          type="button"
          data-testid="sidebar-search"
          aria-keyshortcuts="Meta+K Control+K"
          title={tip(t("common:nav.search"))}
          onClick={onOpenSearch}
          className={entryClass(false)}
        >
          <Search aria-hidden className={iconClass(false)} />
          {!collapsed && (
            <>
              <span className="flex-1 text-left">{t("common:nav.search")}</span>
              <kbd className="font-sans text-[11px] text-gray-500">{searchShortcutLabel()}</kbd>
            </>
          )}
          {collapsed && <span className="sr-only">{t("common:nav.search")}</span>}
        </button>
      </div>

      <div className={`my-3 border-t border-white/10 ${collapsed ? "mx-3" : "mx-4"}`} />

      <div className={`flex flex-col gap-1 ${collapsed ? "px-0" : "px-3"}`}>
        {navEntry(MODELS_ENTRY)}
        {navEntry(KNOWLEDGE_BASE_ENTRY)}
        {navEntry(
          ARENA_ENTRY,
          arenaIndicator && (
            <span
              role="status"
              aria-label={t(arenaIndicator.labelKey)}
              className={`absolute -top-1 -right-1.5 h-2 w-2 rounded-full ${arenaIndicator.className}`}
            />
          )
        )}
      </div>

      {/* The conversations: unfolded only. */}
      <div className="flex-1 min-h-0 mt-4 px-1">
        {!collapsed && (
          <RecentConversations
            items={items}
            selectedId={openConversationId}
            onRename={renameInList}
            onDelete={handleDeleted}
            onRefresh={refreshNow}
            loadError={loadError}
          />
        )}
      </div>

      <div className={`border-t border-white/10 ${collapsed ? "mx-3" : "mx-4"}`} />
      <div className={`flex flex-col gap-1 pt-2 ${collapsed ? "px-0" : "px-3"}`}>
        {navEntry(SETTINGS_ENTRY)}
        {/* Reporting a bug starts on the Diagnostics page: it shows the user
            what to send, lets them copy it, and takes them to the issue form
            or the contact page from there. Hidden during a download.

            The small badge (#485) is the whole surface for errors the app
            recovered from silently: it counts real defects (ERROR/CRITICAL,
            environmental failures excluded -- see utils/bugCounter.js)
            recorded since the later of app launch and the last Diagnostics
            visit, caps its text at "9+", and disappears the moment that page
            is opened. Nothing pops up, ever: this number is it. */}
        {!isDownloading && (
          <Link
            to={DIAGNOSTICS_PATH}
            data-testid="sidebar-report-bug"
            aria-current={isActive(DIAGNOSTICS_PATH) ? "page" : undefined}
            aria-label={bugLabel}
            title={tip(bugLabel)}
            className={entryClass(isActive(DIAGNOSTICS_PATH))}
          >
            <span className="relative inline-flex">
              <Bug aria-hidden className={iconClass(isActive(DIAGNOSTICS_PATH))} />
              {bugCount > 0 && (
                <span
                  data-testid="bug-badge"
                  aria-hidden="true"
                  className="absolute -top-1.5 -right-2 min-w-[16px] h-4 px-[3px] flex items-center justify-center rounded-full bg-red-500 text-white text-[10px] font-semibold leading-none"
                >
                  {bugBadgeLabel}
                </span>
              )}
            </span>
            {!collapsed && <span aria-hidden>{t("common:nav.reportBug")}</span>}
          </Link>
        )}
      </div>
      <ConnectionStatus compact={collapsed} />
    </nav>
  );
}

Sidebar.propTypes = {
  onOpenSearch: PropTypes.func.isRequired,
};
