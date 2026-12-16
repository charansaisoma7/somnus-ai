import { describe, expect, it } from "vitest";

import { MAX_UPLOAD_MB, validateEdf } from "../api";

const file = (name: string, size: number) => ({ name, size }) as File;

describe("validateEdf", () => {
  it("accepts an EDF of reasonable size", () => {
    expect(validateEdf(file("night.EDF", 40 * 1024 ** 2))).toBeNull();
  });
  it("rejects other file types, empty files and oversized files", () => {
    expect(validateEdf(file("night.csv", 100))).toMatch(/not an EDF/);
    expect(validateEdf(file("night.edf", 0))).toMatch(/empty/);
    expect(validateEdf(file("night.edf", (MAX_UPLOAD_MB + 1) * 1024 ** 2))).toMatch(/limit/);
  });
});
