import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { expect, it } from "vitest";
import { PROVIDER_KEY, startProviderMock } from "./providerMock";

it("answers its own key, notes what it was asked, and stops", async () => {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), "erudi-provider-"));
  const provider = await startProviderMock(folder);
  const models = (key) =>
    fetch(`${provider.openaiUrl}/models`, { headers: { Authorization: `Bearer ${key}` } });
  try {
    expect((await models("sk-other")).status).toBe(401);
    expect((await (await models(PROVIDER_KEY)).json()).data[0].id).toBe("mock-large");
    expect(provider.requests().map(({ path: asked }) => asked)).toEqual([
      "/v1/models",
      "/v1/models",
    ]);
    expect(JSON.stringify(provider.requests())).not.toContain(PROVIDER_KEY);
  } finally {
    await provider.stop();
    fs.rmSync(folder, { recursive: true, force: true });
  }
  await expect(models(PROVIDER_KEY)).rejects.toThrow();
});
