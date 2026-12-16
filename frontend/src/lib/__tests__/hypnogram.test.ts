import { describe, expect, it } from "vitest";

import {
  agreement,
  clipRuns,
  epochAtX,
  modeFilter,
  niceTicks,
  stageMinutes,
  toRuns,
  windowAround,
} from "../hypnogram";

describe("toRuns / clipRuns", () => {
  it("collapses repeated stages", () => {
    expect(toRuns([0, 0, 2, 2, 2, 4])).toEqual([
      { stage: 0, start: 0, end: 2 },
      { stage: 2, start: 2, end: 5 },
      { stage: 4, start: 5, end: 6 },
    ]);
    expect(toRuns([])).toEqual([]);
  });
  it("clips runs to a window", () => {
    const runs = toRuns([0, 0, 2, 2, 2, 4]);
    expect(clipRuns(runs, 1, 4)).toEqual([
      { stage: 0, start: 1, end: 2 },
      { stage: 2, start: 2, end: 4 },
    ]);
    expect(clipRuns(runs, 6, 9)).toEqual([]);
  });
});

describe("epochAtX", () => {
  it("maps pixels to epochs inside the window", () => {
    expect(epochAtX(0, 100, 10, 20)).toBe(10);
    expect(epochAtX(55, 100, 10, 20)).toBe(15);
    expect(epochAtX(100, 100, 10, 20)).toBe(19);
    expect(epochAtX(-5, 100, 10, 20)).toBe(10);
  });
  it("survives a zero-width chart", () => {
    expect(epochAtX(30, 0, 10, 20)).toBe(10);
  });
});

describe("windowAround", () => {
  it("centres and stays inside the night", () => {
    expect(windowAround(500, 120, 976)).toEqual([440, 560]);
    expect(windowAround(10, 120, 976)).toEqual([0, 120]);
    expect(windowAround(970, 120, 976)).toEqual([856, 976]);
  });
  it("shrinks to short recordings", () => {
    expect(windowAround(5, 120, 50)).toEqual([0, 50]);
  });
});

describe("agreement / stageMinutes", () => {
  it("ignores unscored epochs", () => {
    expect(agreement([0, 1, 2, 3], [0, 1, 1, -1])).toBeCloseTo(2 / 3);
    expect(agreement([], [])).toBe(0);
  });
  it("counts 30 s epochs as half minutes", () => {
    expect(stageMinutes([0, 0, 2, -1, 4])).toEqual([1, 0, 0.5, 0, 0.5]);
  });
});

describe("modeFilter", () => {
  it("removes single-epoch blips", () => {
    expect(modeFilter([2, 2, 1, 2, 2], 3)).toEqual([2, 2, 2, 2, 2]);
  });
  it("fills unscored epochs with the previous stage", () => {
    expect(modeFilter([3, -1, -1, 3], 1)).toEqual([3, 3, 3, 3]);
  });
  it("keeps the length", () => {
    expect(modeFilter([0, 1, 2, 3, 4, 0, 1], 5)).toHaveLength(7);
  });
});

describe("niceTicks", () => {
  it("picks hourly or two-hourly ticks for a full night by width", () => {
    // 976 epochs = 8 h 8 min. 900 px fits 10 labels: hourly. 700 px fits 7: every 2 h.
    expect(niceTicks(0, 976, 900)).toEqual([0, 120, 240, 360, 480, 600, 720, 840, 960]);
    expect(niceTicks(0, 976, 700)).toEqual([0, 240, 480, 720, 960]);
  });
  it("uses finer round steps when zoomed", () => {
    const t = niceTicks(181, 372, 700);
    expect(t[0]).toBeGreaterThanOrEqual(181);
    const steps = new Set(t.slice(1).map((v, i) => v - t[i]));
    expect(steps.size).toBe(1);
    expect([10, 20, 30, 60]).toContain(Array.from(steps)[0]);
  });
});
