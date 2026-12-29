import { describe, it, expect } from "vitest";
import { greetingPeriod } from "./greeting";

const at = (hour, minute = 0) => new Date(2026, 11, 29, hour, minute);

describe("greetingPeriod", () => {
  it.each([
    [at(5), "morning"],
    [at(11, 59), "morning"],
    [at(12), "afternoon"],
    [at(17, 59), "afternoon"],
    [at(18), "evening"],
    [at(23, 30), "evening"],
    [at(0), "evening"],
    [at(4, 59), "evening"],
  ])("%s is the %s", (date, period) => {
    expect(greetingPeriod(date)).toBe(period);
  });
});
