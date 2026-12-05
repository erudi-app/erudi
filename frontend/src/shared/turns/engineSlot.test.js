import { describe, it, expect, beforeEach } from "vitest";
import {
  getSlotHolder,
  isEngineBusy,
  requestSlot,
  resetEngineSlot,
  subscribeEngineSlot,
} from "./engineSlot";

const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

beforeEach(() => {
  resetEngineSlot();
});

describe("engineSlot", () => {
  it("grants at once when free and frees on release", async () => {
    expect(isEngineBusy()).toBe(false);
    const release = await requestSlot("chat", 7);
    expect(isEngineBusy()).toBe(true);
    release();
    expect(isEngineBusy()).toBe(false);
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
    // The arena request arrived before chat-b: it waits its turn, chat-b
    // behind it.
    expect(order).toEqual(["chat-a"]);
    releaseA();
    const releaseArena = await second;
    await tick();
    expect(order).toEqual(["chat-a", "arena"]);
    releaseArena();
    await third;
    expect(order).toEqual(["chat-a", "arena", "chat-b"]);
  });

  it("a chat request behind an arena hold waits for its release", async () => {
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
    expect(isEngineBusy()).toBe(true);
    // The stale first release must not free the second hold either.
    release1();
    expect(isEngineBusy()).toBe(true);
    release2();
    expect(isEngineBusy()).toBe(false);
  });

  it("names its holder, the same object for the whole hold", async () => {
    expect(getSlotHolder()).toBeNull();
    const releaseArena = await requestSlot("arena", "arena");
    const holder = getSlotHolder();
    expect(holder).toEqual({ scope: "arena", key: "arena" });
    const chat = requestSlot("chat", 12);
    await tick();
    // A waiter is not the holder.
    expect(getSlotHolder()).toBe(holder);
    releaseArena();
    const releaseChat = await chat;
    expect(getSlotHolder()).toEqual({ scope: "chat", key: "12" });
    releaseChat();
    expect(getSlotHolder()).toBeNull();
  });

  it("notifies subscribers on grant and release", async () => {
    let seen = 0;
    const unsubscribe = subscribeEngineSlot(() => {
      seen += 1;
    });
    const release = await requestSlot("chat", "1");
    release();
    expect(seen).toBeGreaterThanOrEqual(2);
    unsubscribe();
  });
});
