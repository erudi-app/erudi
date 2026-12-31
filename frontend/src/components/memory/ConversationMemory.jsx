import React, { useEffect, useState } from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import HelpTip from "../HelpTip";
import ToggleSwitch from "../ToggleSwitch";
import apiClient from "../../services/api/client";
import { memoriesPath } from "../../utils/memoryPaths";

/**
 * The Memory section of the conversation settings window (#578): whether the
 * agent uses the global memory here (`enabled`, saved like the window's other
 * values), and, in a conversation, how many notes it has, with "See", which
 * opens the memory window (`onSeeNotes`). The general switch of the Settings
 * wins: off, the section says so and its own switch waits. So does the one for
 * cloud models (#901) when the conversation is on one (`cloud`). The new
 * conversation's draft (`conversationId` null) has no notes yet.
 */
export default function ConversationMemory({
  conversationId,
  enabled,
  onChange,
  onSeeNotes,
  cloud = false,
}) {
  const { t } = useTranslation();
  const [generalOn, setGeneralOn] = useState(true);
  const [cloudOn, setCloudOn] = useState(true);
  const [notes, setNotes] = useState(null);

  useEffect(() => {
    let live = true;
    // A read that fails is recorded by the API client; the section then shows
    // what it knows.
    apiClient.get("/user_settings/").then(
      (body) => {
        if (!live) return;
        setGeneralOn(body?.agent_memory_enabled !== false);
        setCloudOn(body?.cloud_memory_enabled === true);
      },
      () => {}
    );
    if (conversationId !== null) {
      apiClient.get(memoriesPath({ conversationId })).then(
        (body) => {
          if (live) setNotes(body?.total ?? null);
        },
        () => {}
      );
    }
    return () => {
      live = false;
    };
  }, [conversationId]);

  const heldFromCloud = cloud && !cloudOn;
  const label = t("memory:title");
  return (
    <section data-testid="conversation-memory" aria-label={label}>
      <div className="mb-2 flex items-center gap-1.5">
        <span className="text-[0.72rem] uppercase tracking-wide font-semibold text-gray-300/80">
          {label}
        </span>
        <HelpTip
          label={t("chat:config.help", { field: label })}
          text={t("memory:conversation.help")}
        />
      </div>
      <div className="flex items-center justify-between gap-4 py-1.5">
        <div>
          <div className="text-[14px] text-gray-100">{t("memory:conversation.global")}</div>
          <div className="text-[12px] text-gray-400">
            {t(
              !generalOn
                ? "memory:conversation.generalOff"
                : heldFromCloud
                  ? "memory:conversation.cloudOff"
                  : enabled
                    ? "memory:conversation.globalOn"
                    : "memory:conversation.globalOff"
            )}
          </div>
        </div>
        <ToggleSwitch
          checked={generalOn && !heldFromCloud && enabled}
          onChange={onChange}
          label={t("memory:conversation.global")}
          disabled={!generalOn || heldFromCloud}
        />
      </div>
      {conversationId !== null && (
        <div className="flex items-center justify-between gap-4 py-1.5">
          <div>
            <div className="text-[14px] text-gray-100">{t("memory:conversation.notes")}</div>
            <div data-testid="conversation-notes-count" className="text-[12px] text-gray-400">
              {notes === 0
                ? t("memory:conversation.noNotes")
                : notes !== null && t("memory:conversation.notesCount", { count: notes })}
            </div>
          </div>
          <button
            type="button"
            data-testid="conversation-memory-see"
            onClick={onSeeNotes}
            className="text-[13px] text-gray-200 underline underline-offset-2 hover:text-white"
          >
            {t("memory:conversation.see")}
          </button>
        </div>
      )}
    </section>
  );
}

ConversationMemory.propTypes = {
  conversationId: PropTypes.oneOfType([PropTypes.string, PropTypes.number]),
  enabled: PropTypes.bool.isRequired,
  onChange: PropTypes.func.isRequired,
  onSeeNotes: PropTypes.func,
  cloud: PropTypes.bool,
};
