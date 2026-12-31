import { beforeEach, describe, expect, it } from "vitest";
import { forgetCloudConversations, noteConversation } from "./cloudConversations";
import { getSlotHolder, isEngineBusy, requestSlot, resetEngineSlot } from "./engineSlot";

const PROVIDER = { name: "Mock", reach: "internet" };
const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

beforeEach(() => {
  resetEngineSlot();
  forgetCloudConversations();
});

describe("a conversation on a cloud model", () => {
  it("answers while this computer's engine answers another one", async () => {
    noteConversation({ id: 2, provider: PROVIDER });
    const releaseLocal = await requestSlot("chat", 1);
    const releaseCloud = await requestSlot("arena", 2);
    expect(getSlotHolder()).toEqual({ scope: "chat", key: "1" });
    expect(getSlotHolder(2)).toEqual({ scope: "arena", key: "2" });
    releaseLocal();
    expect(isEngineBusy()).toBe(false);
    releaseCloud();
    expect(getSlotHolder(2)).toBe(null);
  });

  it("never makes the engine look busy", async () => {
    noteConversation({ id: 2, provider: PROVIDER });
    await requestSlot("chat", 2);
    expect(isEngineBusy()).toBe(false);
    await requestSlot("chat", 1);
    expect(isEngineBusy()).toBe(true);
  });

  it("still answers its own messages one after the other", async () => {
    noteConversation({ id: 2, provider: PROVIDER });
    const order = [];
    const release = await requestSlot("chat", 2);
    const second = requestSlot("chat", 2).then((r) => {
      order.push("second");
      return r;
    });
    await tick();
    expect(order).toEqual([]);
    release();
    (await second)();
    expect(order).toEqual(["second"]);
  });

  it("waits for the engine again once back on a model of this computer", async () => {
    noteConversation({ id: 2, provider: PROVIDER });
    noteConversation({ id: 2, provider: null });
    await requestSlot("chat", 1);
    expect(getSlotHolder(2)).toEqual({ scope: "chat", key: "1" });
    // An answer that says nothing of the provider changes nothing.
    noteConversation({ id: 2 });
    expect(getSlotHolder(2)).toEqual({ scope: "chat", key: "1" });
  });
});
