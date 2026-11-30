import { describe, expect, it } from "vitest";

import { ruleParse } from "./agent";

describe("ruleParse style bootstrap", () => {
  it("a bare style name without an intent word still builds that style", () => {
    const plan = ruleParse("江南水乡,清晨薄雾", []);
    expect(plan.ops[0]).toEqual({ op: "spawn_layout", preset: "jiangnan" });
  });

  it("a layout tweak on an empty canvas uses the matched style, not pastoral", () => {
    const plan = ruleParse("秋天的枫叶,黄昏", []);
    expect(plan.ops[0]).toEqual({ op: "spawn_layout", preset: "autumn" });
  });

  it("a layout tweak with no style keyword still falls back to pastoral", () => {
    const plan = ruleParse("黄昏", []);
    expect(plan.ops[0]).toEqual({ op: "spawn_layout", preset: "pastoral" });
  });
});
