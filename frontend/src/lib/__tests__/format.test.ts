import { describe, expect, it } from "vitest";

import { formatBytes, formatEpochTime, formatMinutes, formatPercent } from "../format";

describe("formatMinutes", () => {
  it("formats hours and minutes", () => {
    expect(formatMinutes(437.5)).toBe("7 h 18 min");
    expect(formatMinutes(42)).toBe("42 min");
    expect(formatMinutes(120)).toBe("2 h");
    expect(formatMinutes(0)).toBe("0 min");
  });
  it("handles missing values", () => {
    expect(formatMinutes(null)).toBe("n/a");
    expect(formatMinutes(undefined)).toBe("n/a");
    expect(formatMinutes(Number.NaN)).toBe("n/a");
  });
});

describe("formatEpochTime", () => {
  it("returns the start of the epoch as h:mm:ss", () => {
    expect(formatEpochTime(0)).toBe("0:00:00");
    expect(formatEpochTime(121)).toBe("1:00:30");
    expect(formatEpochTime(975)).toBe("8:07:30");
  });
  it("never goes negative", () => {
    expect(formatEpochTime(-3)).toBe("0:00:00");
  });
});

describe("formatPercent / formatBytes", () => {
  it("rounds percentages", () => {
    expect(formatPercent(0.8734)).toBe("87%");
    expect(formatPercent(0.8734, 1)).toBe("87.3%");
    expect(formatPercent(null)).toBe("n/a");
  });
  it("picks a unit", () => {
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(2048)).toBe("2 KB");
    expect(formatBytes(5.5 * 1024 ** 2)).toBe("5.5 MB");
    expect(formatBytes(3 * 1024 ** 3)).toBe("3.00 GB");
  });
});
