"use client";

import { useState } from "react";

import { formatPercent } from "@/lib/format";
import { STAGES, stageTextColor } from "@/lib/stages";
import { cn, tone } from "@/lib/utils";

type Mode = "share" | "count";

/**
 * Interactive confusion matrix. Rows are the expert's stage, columns the
 * model's. Cells are buttons so keyboard users can read each one.
 */
export function ConfusionMatrix({ matrix }: { matrix: number[][] }) {
  const [mode, setMode] = useState<Mode>("share");
  const [cell, setCell] = useState<[number, number]>([3, 2]);
  const rowTotals = matrix.map((r) => r.reduce((a, b) => a + b, 0));
  const share = (i: number, j: number) => matrix[i][j] / Math.max(1, rowTotals[i]);

  const [ci, cj] = cell;
  const sentence =
    ci === cj
      ? `Of ${rowTotals[ci].toLocaleString("en")} epochs the expert scored ${STAGES[ci]}, the model agreed on ${matrix[ci][cj].toLocaleString("en")} (${formatPercent(share(ci, cj))}).`
      : `Of ${rowTotals[ci].toLocaleString("en")} epochs the expert scored ${STAGES[ci]}, the model called ${matrix[ci][cj].toLocaleString("en")} (${formatPercent(share(ci, cj))}) ${STAGES[cj]}.`;

  const move = (e: React.KeyboardEvent, i: number, j: number) => {
    const d: Record<string, [number, number]> = {
      ArrowUp: [-1, 0],
      ArrowDown: [1, 0],
      ArrowLeft: [0, -1],
      ArrowRight: [0, 1],
    };
    if (!(e.key in d)) return;
    e.preventDefault();
    const ni = Math.min(4, Math.max(0, i + d[e.key][0]));
    const nj = Math.min(4, Math.max(0, j + d[e.key][1]));
    setCell([ni, nj]);
    document.getElementById(`cm-${ni}-${nj}`)?.focus();
  };

  return (
    <div>
      <div
        role="group"
        aria-label="Show cells as"
        className="inline-flex rounded-control bg-ink/5 p-1 text-sm"
      >
        {(
          [
            ["share", "Share of each expert stage"],
            ["count", "Epoch counts"],
          ] as const
        ).map(([m, label]) => (
          <button
            key={m}
            type="button"
            aria-pressed={mode === m}
            onClick={() => setMode(m)}
            className={cn(
              "rounded-[0.5rem] px-3 py-1.5",
              mode === m ? "bg-accent text-accent-ink" : "text-ink-muted hover:text-ink",
            )}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="mt-8 overflow-x-auto">
        <table className="mx-auto border-separate border-spacing-1 text-sm">
          <caption className="sr-only">
            Confusion matrix. Rows: stage scored by the expert. Columns: stage predicted by the
            model.
          </caption>
          <thead>
            <tr>
              <td />
              <th
                colSpan={5}
                scope="colgroup"
                className="pb-2 text-center font-medium text-ink-muted"
              >
                Model said
              </th>
            </tr>
            <tr>
              <th scope="col" className="pr-2 text-right text-xs font-medium text-ink-muted">
                Expert said
              </th>
              {STAGES.map((s) => (
                <th
                  key={s}
                  scope="col"
                  className="pb-1 text-center font-semibold"
                  style={{ color: stageTextColor(s) }}
                >
                  {s}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, i) => (
              <tr key={STAGES[i]}>
                <th
                  scope="row"
                  className="pr-3 text-right font-semibold"
                  style={{ color: stageTextColor(i) }}
                >
                  {STAGES[i]}
                </th>
                {row.map((v, j) => {
                  const f = share(i, j);
                  const strong = f > 0.45;
                  const active = ci === i && cj === j;
                  return (
                    <td key={j} className="p-0">
                      <button
                        id={`cm-${i}-${j}`}
                        tabIndex={active ? 0 : -1}
                        onFocus={() => setCell([i, j])}
                        onMouseEnter={() => setCell([i, j])}
                        onClick={() => setCell([i, j])}
                        onKeyDown={(e) => move(e, i, j)}
                        aria-label={`Expert ${STAGES[i]}, model ${STAGES[j]}: ${v} epochs, ${formatPercent(f)} of expert ${STAGES[i]}`}
                        className={cn(
                          "num flex size-14 items-center justify-center rounded-control transition-shadow sm:size-20 sm:text-base",
                          active && "ring-2 ring-ink",
                        )}
                        style={{
                          // Capped so ink text keeps 4.5:1 on the darkest cell in both themes.
                          background: tone("accent", 0.06 + 0.5 * f),
                          color: tone("ink"),
                          fontWeight: strong ? 600 : 400,
                        }}
                      >
                        {mode === "share" ? formatPercent(f) : v.toLocaleString("en")}
                      </button>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-6 min-h-[3rem] text-center text-ink-muted" aria-live="polite">
        {sentence}
      </p>
    </div>
  );
}
