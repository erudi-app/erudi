import { afterEach, describe, it, expect } from "vitest";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import i18n from "../i18n";
import { callText, explanationText, shellSentences } from "./permissions";

// The card of a shell command: one sentence per kind of effect, built by the
// backend from the command's measured effects (backend/src/shell/effects.py)
// and written here from one template each. The table both sides are held to
// lists every key; this matrix renders every one of them, at the counts a
// language's plural rules tell apart, in every language.
const TABLE = JSON.parse(
  fs.readFileSync(
    fileURLToPath(new URL("../../../backend/tests/fixtures/shell_sentences.json", import.meta.url)),
    "utf8"
  )
);
const LANGUAGES = ["en", "fr", "es", "zh"];
const COUNTS = [0, 1, 2, 42];
// Said with the files it holds: an empty one has a sentence of its own.
const FOLDERS = ["deleted_folder", "replaced_folder", "moved_folder"];
const PARAMS = {
  name: "rapport final é.pdf",
  by: "brouillon.txt",
  to: "archives/rapport.pdf",
  files: 57,
  title: "Répondre en français, ton direct",
  names: "archives/thèse.docx, archives/v2/notes.txt",
};

const card = (key, params) => ({
  kind: "command",
  tool: "bash",
  args: { command: "rm 'rapport final é.pdf'" },
  explanation: { key: "shell", params: { where: "conversation" }, sentences: [{ key, params }] },
});

afterEach(async () => {
  await i18n.changeLanguage("en");
});

describe("a shell command's card sentences", () => {
  for (const language of LANGUAGES) {
    describe(language, () => {
      it("has the place and every template, with both plural forms where counted", () => {
        const explain = i18n.getResourceBundle(language, "permissions").explain.shell;
        for (const where of TABLE.where) {
          expect(typeof explain.where[where]).toBe("string");
        }
        for (const key of TABLE.keys) {
          if (TABLE.counted.includes(key)) {
            expect(typeof explain[`${key}_one`], `${language} ${key}_one`).toBe("string");
            expect(typeof explain[`${key}_other`], `${language} ${key}_other`).toBe("string");
          } else {
            expect(typeof explain[key], `${language} ${key}`).toBe("string");
          }
        }
      });

      it("renders the whole matrix: every value filled, the names whole", async () => {
        await i18n.changeLanguage(language);
        for (const key of TABLE.keys) {
          const counts = TABLE.counted.includes(key) ? COUNTS : [undefined];
          for (const count of counts) {
            const params = count === undefined ? PARAMS : { ...PARAMS, count };
            const [sentence] = shellSentences(card(key, params));
            expect(sentence, `${language} ${key} ${count}`).not.toMatch(/{{|}}/);
            expect(sentence.length).toBeGreaterThan(5);
            if (
              [
                "deleted_file",
                "modified_file",
                "created_file",
                "overwritten",
                "moved_one",
                "moved_folder",
              ].includes(key)
            ) {
              expect(sentence).toContain(PARAMS.name);
            }
            if (["remembers", "notes", "forgets_global", "forgets_note"].includes(key)) {
              expect(sentence).toContain(PARAMS.title);
            }
            if (key.endsWith("_skill")) {
              expect(sentence).toContain(PARAMS.name);
            }
            if (key.startsWith("users_files")) {
              expect(sentence).toContain(PARAMS.names);
            }
            if (count === 0 && FOLDERS.includes(key)) {
              expect(sentence, `${language} ${key}`).not.toContain("0");
              expect(sentence).toContain(PARAMS.name);
            } else if (count !== undefined) {
              expect(sentence).toContain(String(count));
            }
            if (language === "fr") {
              // The app says "ordinateur", never "machine".
              expect(sentence).not.toMatch(/machine/i);
            }
          }
        }
      });
    });
  }

  it("says where the files go: the Trash, in every deleting or replacing sentence", async () => {
    const trash = { en: "Trash", fr: "Corbeille", es: "Papelera", zh: "废纸篓" };
    const losing = [
      "deleted_file",
      "deleted_folder",
      "deleted_files",
      "deleted_items",
      "overwritten",
      "modified_file",
      "modified_many",
      "replaced_folder",
      "replaced_folders",
      "overwritten_many",
      "unlinked",
      "forgets_global",
      "forgets_global_many",
      "forgets_note",
      "forgets_note_many",
      "replaces_skill",
    ];
    for (const language of LANGUAGES) {
      await i18n.changeLanguage(language);
      for (const key of losing) {
        const [sentence] = shellSentences(card(key, { ...PARAMS, count: 3 }));
        expect(sentence, `${language} ${key}`).toContain(trash[language]);
      }
    }
  });

  it("joins the sentences of several effects, most destructive first as sent", () => {
    const call = {
      kind: "command",
      args: { command: "rm a.txt && echo v2 > b.md" },
      explanation: {
        key: "shell",
        params: { where: "conversation" },
        sentences: [
          { key: "deleted_file", params: { name: "a.txt" } },
          { key: "modified_file", params: { name: "b.md" } },
        ],
      },
    };
    expect(explanationText(call)).toBe(
      "Deletes a.txt, which will go to the Trash. Overwrites the content of b.md; the previous version will go to the Trash."
    );
    // The command is shown as it runs, whole.
    expect(callText(call)).toBe("rm a.txt && echo v2 > b.md");
  });

  it("names the folder the user chose, in every language", async () => {
    for (const language of LANGUAGES) {
      await i18n.changeLanguage(language);
      const call = card("deleted_files", { count: 3 });
      call.explanation.params = { where: "folder", folder: "Rapport Q4 & fils" };
      expect(explanationText(call), language).toContain("Rapport Q4 & fils");
    }
  });

  it("falls back to a plain sentence when no template is known", () => {
    const call = {
      kind: "command",
      explanation: {
        key: "shell",
        params: { where: "conversation" },
        sentences: [{ key: "from_a_later_version", params: {} }],
      },
    };
    expect(shellSentences(call)).toEqual(["Changes files in this conversation's folder."]);
  });

  it("leaves every other call to its own sentence", () => {
    expect(
      shellSentences({ explanation: { key: "web_search", params: { query: "x" } } })
    ).toBeNull();
  });
});
