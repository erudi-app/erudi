import { describe, expect, it } from "vitest";
import { offeredIn } from "./echo";

const SAYS = "read an item before you change it";
const request = (tools, system, ...history) =>
  ["[echo-history]", `tools: ${tools}`, `#0 system: ${JSON.stringify(system)}`, ...history].join(
    "\n"
  );

describe("offeredIn", () => {
  it("reads the tools and the system prompt of the request", () => {
    const echo = request("calculator, items_get_item", `You are Erudi.\n\nItems: ${SAYS}.`);
    expect(offeredIn(echo).tools).toEqual(["calculator", "items_get_item"]);
    expect(offeredIn(echo).system).toContain(SAYS);
  });

  it("leaves out what an earlier echo of the conversation quotes", () => {
    const before = request("calculator, items_get_item", `Items: ${SAYS}.`);
    const echo = request(
      "calculator",
      "You are Erudi.",
      '#1 user: "What can you use?"',
      `#2 assistant: ${JSON.stringify(before)}`,
      `#3 user: ${JSON.stringify(`it said: ${SAYS}`)}`
    );
    expect(echo).toContain(SAYS);
    expect(offeredIn(echo)).toEqual({
      tools: ["calculator"],
      system: '#0 system: "You are Erudi."',
    });
  });

  it("has no tool when the request carries none", () => {
    expect(offeredIn(request("none", "x")).tools).toEqual([]);
  });

  it("refuses an answer that is no echo", () => {
    expect(() => offeredIn("Hello")).toThrow("not an echo");
  });
});
