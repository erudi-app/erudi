import React, { useCallback, useRef, useState } from "react";
import PropTypes from "prop-types";
import { useTranslation } from "react-i18next";
import ModalShell from "../modals/ModalShell";
import SegmentedControl from "../SegmentedControl";
import MemoryList from "./MemoryList";

const HERE = "here";
const EVERYWHERE = "everywhere";

/**
 * The small window the memory command opens, and "See" in the conversation's
 * settings: this conversation's notes and the global memory, in two tabs. An
 * ephemeral conversation has no notes, and says so. An edit not saved keeps
 * the window open and its tab: only Save or Cancel ends it.
 */
export default function MemoryWindow({ isOpen, onClose, conversationId, ephemeral = false }) {
  const { t } = useTranslation();
  const [tab, setTab] = useState(HERE);
  // How many gestures waited for the edit under way.
  const [blocked, setBlocked] = useState(0);
  const dirtyRef = useRef(false);
  const hearDirty = useCallback((dirty) => {
    dirtyRef.current = dirty;
    if (!dirty) setBlocked(0);
  }, []);
  const unlessEditing = (gesture) => {
    if (dirtyRef.current) setBlocked((count) => count + 1);
    else gesture();
  };

  const tabs = [
    { value: HERE, label: t("memory:window.here"), testId: "memory-tab-here", tone: "good" },
    {
      value: EVERYWHERE,
      label: t("memory:window.everywhere"),
      testId: "memory-tab-global",
      tone: "good",
    },
  ];

  return (
    <ModalShell
      isOpen={isOpen}
      onClose={() =>
        unlessEditing(() => {
          setTab(HERE);
          onClose();
        })
      }
      title={t("memory:title")}
    >
      {isOpen && (
        <div data-testid="memory-window" className="flex flex-col items-start gap-4">
          <SegmentedControl
            label={t("memory:title")}
            options={tabs}
            value={tab}
            onChange={(next) => unlessEditing(() => setTab(next))}
          />
          <div className="w-full">
            {tab === HERE && ephemeral ? (
              <p className="text-[13px] text-[var(--ink-dim)]">{t("memory:window.ephemeral")}</p>
            ) : (
              <MemoryList
                key={tab}
                conversationId={tab === HERE ? conversationId : null}
                blocked={blocked}
                onDirty={hearDirty}
              />
            )}
          </div>
        </div>
      )}
    </ModalShell>
  );
}

MemoryWindow.propTypes = {
  isOpen: PropTypes.bool.isRequired,
  onClose: PropTypes.func.isRequired,
  conversationId: PropTypes.oneOfType([PropTypes.string, PropTypes.number]).isRequired,
  ephemeral: PropTypes.bool,
};
