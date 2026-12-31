/**
 * Static translation bundle (#385).
 *
 * Every namespace of every language is imported here so webpack inlines the
 * catalogs into the renderer bundle — the packaged app runs under a strict
 * CSP with no remote loading, and the boot screen must already speak the
 * user's language before the backend is reachable. Adding a namespace means
 * adding it to NAMESPACES and one import per language; `locales.test.js`
 * fails if a language is missing a file or a key.
 */
import enArena from "../locales/en/arena.json";
import enChat from "../locales/en/chat.json";
import enCommon from "../locales/en/common.json";
import enDiagnostics from "../locales/en/diagnostics.json";
import enDownloads from "../locales/en/downloads.json";
import enErrors from "../locales/en/errors.json";
import enKnowledgeBase from "../locales/en/knowledgeBase.json";
import enLanding from "../locales/en/landing.json";
import enMain from "../locales/en/main.json";
import enMcp from "../locales/en/mcp.json";
import enMemory from "../locales/en/memory.json";
import enProviders from "../locales/en/providers.json";
import enModels from "../locales/en/models.json";
import enPermissions from "../locales/en/permissions.json";
import enSettings from "../locales/en/settings.json";
import enSkills from "../locales/en/skills.json";

import frArena from "../locales/fr/arena.json";
import frChat from "../locales/fr/chat.json";
import frCommon from "../locales/fr/common.json";
import frDiagnostics from "../locales/fr/diagnostics.json";
import frDownloads from "../locales/fr/downloads.json";
import frErrors from "../locales/fr/errors.json";
import frKnowledgeBase from "../locales/fr/knowledgeBase.json";
import frLanding from "../locales/fr/landing.json";
import frMain from "../locales/fr/main.json";
import frMcp from "../locales/fr/mcp.json";
import frMemory from "../locales/fr/memory.json";
import frProviders from "../locales/fr/providers.json";
import frModels from "../locales/fr/models.json";
import frPermissions from "../locales/fr/permissions.json";
import frSettings from "../locales/fr/settings.json";
import frSkills from "../locales/fr/skills.json";

import esArena from "../locales/es/arena.json";
import esChat from "../locales/es/chat.json";
import esCommon from "../locales/es/common.json";
import esDiagnostics from "../locales/es/diagnostics.json";
import esDownloads from "../locales/es/downloads.json";
import esErrors from "../locales/es/errors.json";
import esKnowledgeBase from "../locales/es/knowledgeBase.json";
import esLanding from "../locales/es/landing.json";
import esMain from "../locales/es/main.json";
import esMcp from "../locales/es/mcp.json";
import esMemory from "../locales/es/memory.json";
import esProviders from "../locales/es/providers.json";
import esModels from "../locales/es/models.json";
import esPermissions from "../locales/es/permissions.json";
import esSettings from "../locales/es/settings.json";
import esSkills from "../locales/es/skills.json";

import zhArena from "../locales/zh/arena.json";
import zhChat from "../locales/zh/chat.json";
import zhCommon from "../locales/zh/common.json";
import zhDiagnostics from "../locales/zh/diagnostics.json";
import zhDownloads from "../locales/zh/downloads.json";
import zhErrors from "../locales/zh/errors.json";
import zhKnowledgeBase from "../locales/zh/knowledgeBase.json";
import zhLanding from "../locales/zh/landing.json";
import zhMain from "../locales/zh/main.json";
import zhMcp from "../locales/zh/mcp.json";
import zhMemory from "../locales/zh/memory.json";
import zhProviders from "../locales/zh/providers.json";
import zhModels from "../locales/zh/models.json";
import zhPermissions from "../locales/zh/permissions.json";
import zhSettings from "../locales/zh/settings.json";
import zhSkills from "../locales/zh/skills.json";

export const NAMESPACES = [
  "common",
  "settings",
  "mcp",
  "memory",
  "providers",
  "models",
  "downloads",
  "chat",
  "arena",
  "knowledgeBase",
  "landing",
  "errors",
  "main",
  "diagnostics",
  "permissions",
  "skills",
];

export const DEFAULT_NAMESPACE = "common";

export const resources = {
  en: {
    arena: enArena,
    chat: enChat,
    common: enCommon,
    diagnostics: enDiagnostics,
    downloads: enDownloads,
    errors: enErrors,
    knowledgeBase: enKnowledgeBase,
    landing: enLanding,
    main: enMain,
    mcp: enMcp,
    memory: enMemory,
    providers: enProviders,
    models: enModels,
    permissions: enPermissions,
    settings: enSettings,
    skills: enSkills,
  },
  fr: {
    arena: frArena,
    chat: frChat,
    common: frCommon,
    diagnostics: frDiagnostics,
    downloads: frDownloads,
    errors: frErrors,
    knowledgeBase: frKnowledgeBase,
    landing: frLanding,
    main: frMain,
    mcp: frMcp,
    memory: frMemory,
    providers: frProviders,
    models: frModels,
    permissions: frPermissions,
    settings: frSettings,
    skills: frSkills,
  },
  es: {
    arena: esArena,
    chat: esChat,
    common: esCommon,
    diagnostics: esDiagnostics,
    downloads: esDownloads,
    errors: esErrors,
    knowledgeBase: esKnowledgeBase,
    landing: esLanding,
    main: esMain,
    mcp: esMcp,
    memory: esMemory,
    providers: esProviders,
    models: esModels,
    permissions: esPermissions,
    settings: esSettings,
    skills: esSkills,
  },
  zh: {
    arena: zhArena,
    chat: zhChat,
    common: zhCommon,
    diagnostics: zhDiagnostics,
    downloads: zhDownloads,
    errors: zhErrors,
    knowledgeBase: zhKnowledgeBase,
    landing: zhLanding,
    main: zhMain,
    mcp: zhMcp,
    memory: zhMemory,
    providers: zhProviders,
    models: zhModels,
    permissions: zhPermissions,
    settings: zhSettings,
    skills: zhSkills,
  },
};
