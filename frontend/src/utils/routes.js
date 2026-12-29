// Single source of truth for in-app route paths, so a path is never hand-typed
// (and mistyped) at a call site: App.jsx declares its routes with these, and
// every navigation and link uses them. The conversation route is PLURAL — a
// singular "/erudi/conversation/:id" navigation silently hit the catch-all
// redirect (#133).

/**
 * The home page: a new conversation (greeting, composer, model line). Where
 * the app opens, and where `/`, `/erudi` and an unknown route lead. Its path
 * stays `/erudi/chat`: deep links (`?model=`) and the end-to-end suite use it.
 */
export const HOME_PATH = "/erudi/chat";

/** The route of a single conversation (`:id`), as App.jsx declares it. */
export const CONVERSATION_ROUTE = "/erudi/conversations/:id";

/** Path to a single conversation by id. */
export const conversationPath = (id) => `/erudi/conversations/${id}`;

/** Path to the Models page: installed models, the catalog, and re-binding an orphaned assistant. */
export const MODELS_PATH = "/erudi/models";

/** Path to the Arena: one prompt answered by two models side by side. */
export const ARENA_PATH = "/erudi/arena";

/** Path to the Knowledge bases page. */
export const KNOWLEDGE_BASE_PATH = "/erudi/attach_knowledge_base";

/** Path to the app settings page. */
export const SETTINGS_PATH = "/erudi/settings";

/** Path to the diagnostics page (the bug entry at the bottom of the sidebar). */
export const DIAGNOSTICS_PATH = "/erudi/diagnostics";

/** The home page with `model` (a model's id or exact name) preselected. */
export const homeWithModelPath = (model) => `${HOME_PATH}?model=${encodeURIComponent(model)}`;

/** The Knowledge bases page with `model` (a model's name) preselected. */
export const knowledgeBaseWithModelPath = (model) =>
  `${KNOWLEDGE_BASE_PATH}?model=${encodeURIComponent(model)}`;

/** Whether `pathname` is a conversation's route (any id). */
export const isConversationPath = (pathname) =>
  typeof pathname === "string" && pathname.startsWith("/erudi/conversations/");
