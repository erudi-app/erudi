import { describe, it, expect, beforeEach } from "vitest";
import {
  engineSlotVersion,
  isEngineBusy,
  requestSlot,
  resetEngineSlot,
  slotHolder,
  subscribeEngineSlot,
} from "./engineSlot";

const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

beforeEach(() => {
  resetEngineSlot();
});

describe("engineSlot", () => {
  it("grants at once when free and reports the holder", async () => {
    expect(isEngineBusy()).toBe(false);
    const release = await requestSlot("chat", 7);
    expect(isEngineBusy()).toBe(true);
    expect(slotHolder()).toEqual({ scope: "chat", key: "7" });
    release();
    expect(isEngineBusy()).toBe(false);
    expect(slotHolder()).toBe(null);
  });

  it("grants strictly by arrival time across the chat and arena scopes", async () => {
    const order = [];
    const first = requestSlot("chat", "a").then((r) => {
      order.push("chat-a");
      return r;
    });
    const second = requestSlot("arena", "arena").then((r) => {
      order.push("arena");
      return r;
    });
    const third = requestSlot("chat", "b").then((r) => {
      order.push("chat-b");
      return r;
    });

    const releaseA = await first;
    await tick();
    // The Arena arrived before chat-b: it waits its turn, chat-b behind it.
    expect(order).toEqual(["chat-a"]);
    releaseA();
    const releaseArena = await second;
    await tick();
    expect(order).toEqual(["chat-a", "arena"]);
    expect(slotHolder()).toEqual({ scope: "arena", key: "arena" });
    releaseArena();
    await third;
    expect(order).toEqual(["chat-a", "arena", "chat-b"]);
  });

  it("a chat request behind an Arena hold waits for its release", async () => {
    const releaseArena = await requestSlot("arena", "arena");
    let granted = false;
    const pending = requestSlot("chat", "1").then((r) => {
      granted = true;
      return r;
    });
    await tick();
    expect(granted).toBe(false);
    releaseArena();
    await pending;
    expect(granted).toBe(true);
  });

  it("release is idempotent per hold: a double release frees one grant only", async () => {
    const release1 = await requestSlot("chat", "1");
    const second = requestSlot("chat", "2");
    release1();
    release1();
    const release2 = await second;
    expect(slotHolder()).toEqual({ scope: "chat", key: "2" });
    // The stale first release must not free the second hold either.
    release1();
    expect(slotHolder()).toEqual({ scope: "chat", key: "2" });
    release2();
    expect(isEngineBusy()).toBe(false);
  });

  it("notifies subscribers on grant and release", async () => {
    let seen = 0;
    const unsubscribe = subscribeEngineSlot(() => {
      seen += 1;
    });
    const before = engineSlotVersion();
    const release = await requestSlot("chat", "1");
    release();
    expect(seen).toBeGreaterThanOrEqual(2);
    expect(engineSlotVersion()).toBeGreaterThan(before);
    unsubscribe();
  });
});
