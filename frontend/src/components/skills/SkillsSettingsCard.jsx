import React, { useCallback, useEffect, useRef, useState } from "react";
import PropTypes from "prop-types";
import { FolderOpen, Puzzle, Trash2, Upload, WandSparkles } from "lucide-react";
import { useTranslation } from "react-i18next";
import SettingsCard from "../SettingsCard";
import ToggleSwitch from "../ToggleSwitch";
import ConfirmDialog from "../modals/ConfirmDialog";
import apiClient from "../../services/api/client";
import {
  BUILT_IN,
  problemText,
  refusalText,
  skillDescription,
  skillPath,
} from "../../utils/skills";

// A name that is taken (the backend's reason), and what the window asks.
const TAKEN = Object.freeze({
  already_installed: "skills:replace.body",
  built_in: "permissions:explain.shell.overrides_skill",
});
// Where a skill is imported from, and what the menu says of each.
const SOURCES = Object.freeze({ folder: "skills:importFolder", zip: "skills:importZip" });

/** The button of the card, and the two places a skill is imported from. */
function ImportButton({ busy, onImport }) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const rootRef = useRef(null);
  useEffect(() => {
    if (!open) return undefined;
    const close = (event) => {
      if (
        event.key === "Escape" ||
        (event.type === "mousedown" && !rootRef.current?.contains(event.target))
      ) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", close);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", close);
    };
  }, [open]);
  const choose = (from) => {
    setOpen(false);
    onImport(from);
  };
  return (
    <div ref={rootRef} className="relative">
      <button
        type="button"
        data-testid="skill-import"
        aria-haspopup="menu"
        aria-expanded={open}
        disabled={busy}
        onClick={() => setOpen((value) => !value)}
        className="flex items-center gap-2 whitespace-nowrap rounded-lg border border-[var(--line-strong)] px-3.5 py-1.5 text-[13px] text-[var(--ink)] transition-colors hover:bg-white/5 disabled:cursor-not-allowed disabled:opacity-50"
      >
        <Upload className="h-4 w-4" aria-hidden />
        {t(busy ? "skills:importing" : "skills:import")}
      </button>
      {open && (
        <div
          role="menu"
          className="absolute right-0 top-full z-10 mt-1 w-max rounded-xl border border-[var(--line-strong)] bg-[var(--surface-2)] py-1 shadow-xl"
        >
          {Object.entries(SOURCES).map(([from, label], at) => (
            <button
              key={from}
              type="button"
              role="menuitem"
              autoFocus={at === 0}
              data-testid={`skill-import-${from}`}
              onClick={() => choose(from)}
              className="block w-full px-4 py-2 text-left text-[13px] text-[var(--ink)] hover:bg-white/5 focus:bg-white/5 focus:outline-none"
            >
              {t(label)}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

ImportButton.propTypes = { busy: PropTypes.bool.isRequired, onImport: PropTypes.func.isRequired };

/** One skill: what it does, where it comes from, its switch. */
function SkillRow({ skill, onSwitch, onDelete }) {
  const { t } = useTranslation();
  const Icon = skill.origin === BUILT_IN ? WandSparkles : Puzzle;
  const facts = [
    t(`skills:origin.${skill.origin}`),
    skill.files > 1 && t("skills:files", { count: skill.files }),
    skill.scripts > 0 && t("skills:scripts", { count: skill.scripts }),
  ].filter(Boolean);
  return (
    <li
      data-testid="skill-row"
      data-skill={skill.name}
      className="flex items-center justify-between gap-4 border-b border-[var(--line)] px-4 py-3 last:border-b-0"
    >
      <Icon className="h-4 w-4 shrink-0 text-[var(--ink-dim)]" aria-hidden />
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-baseline gap-x-2">
          <span className="break-all text-[14px] text-[var(--ink)]">{skill.name}</span>
          <span className="text-[12px] text-[var(--ink-faint)]">{facts.join(" · ")}</span>
        </div>
        {skill.problem ? (
          <div className="text-[12px] text-amber-300/90">{problemText(skill.problem)}</div>
        ) : (
          <div className="line-clamp-2 break-words text-[12px] text-[var(--ink-dim)]">
            {skillDescription(skill)}
          </div>
        )}
      </div>
      {skill.origin !== BUILT_IN && (
        <button
          type="button"
          data-testid="skill-delete"
          aria-label={t("skills:deleteLabel", { name: skill.name })}
          title={t("skills:deleteLabel", { name: skill.name })}
          onClick={() => onDelete(skill)}
          className="rounded p-1 text-[var(--ink-faint)] transition-colors hover:text-red-300"
        >
          <Trash2 className="h-4 w-4" aria-hidden />
        </button>
      )}
      {!skill.problem && (
        <ToggleSwitch
          checked={skill.enabled}
          onChange={(enabled) => onSwitch(skill, enabled)}
          label={t("skills:switchLabel", { name: skill.name })}
        />
      )}
    </li>
  );
}

SkillRow.propTypes = {
  skill: PropTypes.shape({
    name: PropTypes.string.isRequired,
    description: PropTypes.string,
    origin: PropTypes.string.isRequired,
    enabled: PropTypes.bool,
    problem: PropTypes.string,
    files: PropTypes.number,
    scripts: PropTypes.number,
  }).isRequired,
  onSwitch: PropTypes.func.isRequired,
  onDelete: PropTypes.func.isRequired,
};

/**
 * The Settings page's Skills card (#542): every skill with where it comes from
 * and its switch, the folders that are no skill with the reason, "Import a
 * skill" (a folder or a zip) and "Open the folder". The folders are the store,
 * so the list is read again when the window comes back. An import whose name is
 * taken asks before it replaces the installed one, or the built-in one. What a skill says of itself
 * reaches no log (`data-private`).
 */
export default function SkillsSettingsCard() {
  const { t } = useTranslation();
  const [skills, setSkills] = useState(null);
  const [notice, setNotice] = useState(null);
  const [importing, setImporting] = useState(false);
  // `{ path, name, question }`: an import that waits to replace the skill `name`.
  const [replacing, setReplacing] = useState(null);
  const [deleting, setDeleting] = useState(null);
  const requestRef = useRef(0);

  const load = useCallback(() => {
    const request = ++requestRef.current;
    return apiClient.get("/skills/").then(
      (body) => {
        if (request === requestRef.current) setSkills(body.items);
      },
      () => {
        // The API client recorded the failure; the card says it.
        if (request === requestRef.current) setNotice(t("skills:errors.load"));
      }
    );
  }, [t]);

  useEffect(() => {
    load();
    window.addEventListener("focus", load);
    return () => {
      requestRef.current += 1;
      window.removeEventListener("focus", load);
    };
  }, [load]);

  const install = async (path, replace) => {
    setNotice(null);
    setImporting(true);
    try {
      await apiClient.post("/skills/import", { path, replace });
    } catch (error) {
      const question = TAKEN[error?.reason];
      if (question) {
        setReplacing({ path, name: error.data.error.detail.name, question });
      } else {
        setNotice(refusalText(error));
      }
    }
    setImporting(false);
    await load();
  };
  const importFrom = async (from) => {
    const path = await (from === "zip"
      ? window.skillsAPI?.pickZip()
      : window.electron?.openDirectory());
    if (path) await install(path, false);
  };

  const show = (name, enabled) =>
    setSkills((all) => all.map((one) => (one.name === name ? { ...one, enabled } : one)));
  const switchSkill = async (skill, enabled) => {
    setNotice(null);
    show(skill.name, enabled);
    try {
      await apiClient.patch(skillPath(skill.name), { enabled });
    } catch {
      // The API client recorded the failure; the switch goes back.
      show(skill.name, skill.enabled);
      setNotice(t("skills:errors.switch"));
    }
  };
  const deleteSkill = async () => {
    const { name } = deleting;
    setDeleting(null);
    setNotice(null);
    try {
      await apiClient.delete(skillPath(name));
    } catch (error) {
      if (error?.status !== 404) {
        setNotice(error?.reason ? refusalText(error) : t("skills:errors.delete"));
      }
    }
    await load();
  };
  const openFolder = async () => {
    setNotice((await window.skillsAPI?.openFolder()) ? null : t("skills:errors.folder"));
  };

  return (
    <div data-testid="settings-skills">
      <SettingsCard
        icon={<Puzzle className="w-5 h-5 text-[var(--fit-good)]" />}
        title={t("skills:title")}
        description={t("skills:description")}
        control={<ImportButton busy={importing} onImport={importFrom} />}
      >
        <div className="-ml-14 flex flex-col gap-3" data-private="">
          {skills?.length > 0 && (
            <ul className="custom-scroll max-h-96 overflow-y-auto rounded-xl border border-[var(--line)]">
              {skills.map((skill) => (
                <SkillRow
                  key={skill.name}
                  skill={skill}
                  onSwitch={switchSkill}
                  onDelete={setDeleting}
                />
              ))}
            </ul>
          )}
          {notice && (
            <p role="alert" className="text-[12px] text-red-300/90">
              {notice}
            </p>
          )}
          <button
            type="button"
            data-testid="skills-open-folder"
            onClick={openFolder}
            className="flex items-center gap-1.5 self-end text-[13px] text-[var(--ink-dim)] transition-colors hover:text-[var(--ink)]"
          >
            <FolderOpen className="h-4 w-4" aria-hidden />
            {t("skills:openFolder")}
          </button>
        </div>
      </SettingsCard>
      <ConfirmDialog
        testId="skill-replace-dialog"
        isOpen={replacing !== null}
        title={t("skills:replace.title")}
        message={replacing ? t(replacing.question, { name: replacing.name }) : ""}
        confirmLabel={t("skills:replace.confirm")}
        onConfirm={() => {
          setReplacing(null);
          install(replacing.path, true);
        }}
        onClose={() => setReplacing(null)}
      />
      <ConfirmDialog
        testId="skill-delete-dialog"
        isOpen={deleting !== null}
        danger
        title={t("skills:delete.title")}
        message={t("skills:delete.body", { name: deleting?.name })}
        confirmLabel={t("skills:delete.confirm")}
        onConfirm={deleteSkill}
        onClose={() => setDeleting(null)}
      />
    </div>
  );
}
