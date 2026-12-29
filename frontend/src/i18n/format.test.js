import { describe, it, expect, beforeEach } from "vitest";
import i18n from "./index";
import {
  formatNumber,
  formatFileSize,
  formatDate,
  formatPercent,
  formatList,
  formatRelativeDay,
  currentLocale,
} from "./format";
import { displayModelSize } from "../utils/modelSize";

describe("format helpers follow the active language", () => {
  beforeEach(async () => {
    await i18n.changeLanguage("en");
  });

  it("maps the app language to an Intl locale", async () => {
    expect(currentLocale()).toBe("en-US");
    await i18n.changeLanguage("fr");
    expect(currentLocale()).toBe("fr-FR");
    await i18n.changeLanguage("es");
    expect(currentLocale()).toBe("es-ES");
    await i18n.changeLanguage("zh");
    expect(currentLocale()).toBe("zh-CN");
  });

  it("formats sizes in decimal GB/MB with locale decimals and translated units", async () => {
    expect(formatFileSize(1_500_000_000)).toBe("1.5 GB");
    expect(formatFileSize(512_000_000)).toBe("512 MB");
    expect(formatFileSize(0)).toBe("0 B");
    await i18n.changeLanguage("fr");
    expect(formatFileSize(1_500_000_000)).toBe("1,5 Go");
  });

  // Files and transfers count in decimal units, like the model card (#753).
  it.each(["en", "fr"])("gives the card's size for the same bytes in %s (#753)", async (lang) => {
    await i18n.changeLanguage(lang);
    const bytes = 2_279_000_000;
    expect(formatFileSize(bytes)).toBe(displayModelSize({ artifact_size_bytes: bytes }));
  });

  it("formats percentages", async () => {
    expect(formatPercent(42.256)).toBe("42.3%");
    await i18n.changeLanguage("fr");
    expect(formatPercent(42.256)).toBe("42,3 %");
  });

  it("formats dates in the active locale", async () => {
    const d = new Date(2026, 0, 31, 14, 5);
    expect(formatDate(d, { dateStyle: "medium" })).toBe("Jan 31, 2026");
    await i18n.changeLanguage("fr");
    expect(formatDate(d, { dateStyle: "medium" })).toBe("31 janv. 2026");
  });

  it("is safe on non-numeric input", () => {
    expect(formatNumber(undefined)).toBe("");
    expect(formatFileSize(null)).toBe("");
    expect(formatDate("not a date")).toBe("");
  });

  it("joins a list with the active language's separators", async () => {
    const files = ["a.pdf", "b.txt", "c.docx"];
    expect(formatList(files)).toBe("a.pdf, b.txt, and c.docx");
    await i18n.changeLanguage("fr");
    expect(formatList(files)).toBe("a.pdf, b.txt et c.docx");
    await i18n.changeLanguage("zh");
    expect(formatList(files)).toBe("a.pdf、b.txt和c.docx");
    expect(formatList(["a.pdf"])).toBe("a.pdf");
  });

  it("says how long ago a date was, short, by calendar day", async () => {
    const now = new Date(2026, 11, 29, 9, 30);
    const at = (month, day, hour = 12) => new Date(2026, month, day, hour);
    expect(formatRelativeDay(at(11, 29, 8), now)).toBe("8:00 AM");
    expect(formatRelativeDay(at(11, 28, 23), now)).toBe("yesterday");
    expect(formatRelativeDay(at(11, 26), now)).toBe("3 d");
    expect(formatRelativeDay(at(10, 29), now)).toBe("30 d");
    expect(formatRelativeDay(at(10, 28), now)).toBe("Nov 28");
    expect(formatRelativeDay(new Date(2025, 4, 2), now)).toBe("May 2, 2025");
    expect(formatRelativeDay("not a date", now)).toBe("");
    await i18n.changeLanguage("fr");
    expect(formatRelativeDay(at(11, 28), now)).toBe("hier");
    expect(formatRelativeDay(at(11, 26), now)).toBe("3 j");
    expect(formatRelativeDay(at(11, 29, 14), now)).toBe("14:00");
  });
});
