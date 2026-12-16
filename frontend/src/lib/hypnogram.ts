/** Pure helpers for hypnogram geometry and summaries (unit-tested). */

export interface Run {
  stage: number;
  start: number; // first epoch
  end: number; // exclusive
}

/** Collapse a per-epoch stage array into runs of identical stages. */
export function toRuns(hyp: readonly number[]): Run[] {
  const runs: Run[] = [];
  for (let i = 0; i < hyp.length; i++) {
    const last = runs[runs.length - 1];
    if (last && last.stage === hyp[i]) last.end = i + 1;
    else runs.push({ stage: hyp[i], start: i, end: i + 1 });
  }
  return runs;
}

/** Runs clipped to the visible window [from, to). */
export function clipRuns(runs: readonly Run[], from: number, to: number): Run[] {
  const out: Run[] = [];
  for (const r of runs) {
    if (r.end <= from || r.start >= to) continue;
    out.push({ stage: r.stage, start: Math.max(r.start, from), end: Math.min(r.end, to) });
  }
  return out;
}

export function clamp(x: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, x));
}

/** Epoch under a pixel x, for a window [from, to) drawn across `width` px. */
export function epochAtX(x: number, width: number, from: number, to: number): number {
  if (width <= 0) return from;
  const e = Math.floor(from + (x / width) * (to - from));
  return clamp(e, from, to - 1);
}

/** Window of `size` epochs centred on `centre`, kept inside [0, n). */
export function windowAround(centre: number, size: number, n: number): [number, number] {
  const s = Math.min(size, n);
  const start = clamp(Math.round(centre - s / 2), 0, n - s);
  return [start, start + s];
}

/** Share of epochs where two hypnograms agree, ignoring unscored (-1) epochs. */
export function agreement(a: readonly number[], b: readonly number[]): number {
  let same = 0;
  let total = 0;
  for (let i = 0; i < Math.min(a.length, b.length); i++) {
    if (a[i] < 0 || b[i] < 0) continue;
    total++;
    if (a[i] === b[i]) same++;
  }
  return total ? same / total : 0;
}

/**
 * Sliding-window mode filter (odd `size`); unscored epochs (-1) take the
 * previous valid stage. Used to keep the landing animation calm.
 */
export function modeFilter(hyp: readonly number[], size: number, nStages = 5): number[] {
  const filled: number[] = [];
  let prev = 0;
  for (const s of hyp) {
    prev = s >= 0 ? s : prev;
    filled.push(prev);
  }
  const half = Math.floor(size / 2);
  return filled.map((_, i) => {
    const counts = new Array<number>(nStages).fill(0);
    for (let j = Math.max(0, i - half); j <= Math.min(filled.length - 1, i + half); j++) {
      counts[filled[j]]++;
    }
    let best = filled[i];
    for (let s = 0; s < nStages; s++) if (counts[s] > counts[best]) best = s;
    return best;
  });
}

/** Minutes per stage index. */
export function stageMinutes(hyp: readonly number[], nStages = 5, epochSec = 30): number[] {
  const out = new Array<number>(nStages).fill(0);
  for (const s of hyp) if (s >= 0 && s < nStages) out[s] += epochSec / 60;
  return out;
}

/** Tick epochs at a round step (5 min to 2 h) that fits about one label per 90 px. */
export function niceTicks(from: number, to: number, plotW: number): number[] {
  const spanMin = (to - from) / 2;
  const want = Math.max(2, Math.floor(plotW / 90));
  const step = [5, 10, 15, 30, 60, 120, 240].find((m) => spanMin / m <= want) ?? 240;
  const out: number[] = [];
  for (let m = Math.ceil(from / 2 / step) * step; m * 2 < to; m += step) out.push(m * 2);
  return out;
}
