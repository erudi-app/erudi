// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, afterEach } from "vitest";
import { render, cleanup } from "@testing-library/react";
import InfoRow from "./InfoRow";

afterEach(cleanup);

// The label and value it renders are read by KnowledgeBasePage's rating tests;
// what is left here is the rating's colour mark.
describe("InfoRow", () => {
  it("shows a colored bullet, unless an icon is given", () => {
    const { container, rerender } = render(
      <InfoRow label="Status" bullet="bg-green-500">
        OK
      </InfoRow>
    );
    expect(container.querySelector(".bg-green-500")).not.toBeNull();

    rerender(
      <InfoRow label="Status" bullet="bg-green-500" icon={<span data-icon="x" />}>
        OK
      </InfoRow>
    );
    expect(container.querySelector("[data-icon='x']")).not.toBeNull();
    expect(container.querySelector(".bg-green-500")).toBeNull();
  });
});
