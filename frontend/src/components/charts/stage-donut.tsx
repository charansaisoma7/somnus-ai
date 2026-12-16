"use client";

import { arc, pie } from "d3-shape";
import { useState } from "react";

import type { SleepStats } from "@/lib/api";
import { formatMinutes, formatPercent } from "@/lib/format";
import { STAGES, stageColor } from "@/lib/stages";
import { cn } from "@/lib/utils";

const SIZE = 180;

/** Time in each stage over the analysed window, with Wake shown as part of time in bed. */
export function StageDonut({ stats }: { stats: SleepStats }) {
  const [active, setActive] = useState<number | null>(null);
  const minutes = STAGES.map((s) => stats.stages[s]?.minutes ?? 0);
  const arcs = pie<number>().sort(null).padAngle(0.02)(minutes);
  const path = arc<(typeof arcs)[number]>()
    .innerRadius(SIZE / 2 - 26)
    .outerRadius(SIZE / 2 - 2)
    .cornerRadius(3);
  const tib = stats.time_in_bed_min || 1;

  return (
    <div className="flex flex-col items-center gap-6 sm:flex-row sm:items-center lg:flex-col xl:flex-row">
      <div className="relative shrink-0" style={{ width: SIZE, height: SIZE }}>
        <svg width={SIZE} height={SIZE} aria-hidden>
          <g transform={`translate(${SIZE / 2},${SIZE / 2})`}>
            {arcs.map((a, k) => (
              <path
                key={STAGES[k]}
                d={path(a) ?? ""}
                style={{ fill: stageColor(k, active == null || active === k ? 1 : 0.3) }}
                className="transition-[fill]"
              />
            ))}
          </g>
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
          <span className="display num text-xl">{formatMinutes(stats.total_sleep_time_min)}</span>
          <span className="text-xs text-ink-muted">asleep</span>
        </div>
      </div>
      <table className="w-full text-sm">
        <caption className="sr-only">Time in each stage</caption>
        <thead className="sr-only">
          <tr>
            <th>Stage</th>
            <th>Time</th>
            <th>Share</th>
          </tr>
        </thead>
        <tbody>
          {STAGES.map((s, k) => {
            const st = stats.stages[s];
            const share = k === 0 ? (st?.minutes ?? 0) / tib : (st?.percent_of_tst ?? 0) / 100;
            return (
              <tr
                key={s}
                tabIndex={0}
                onMouseEnter={() => setActive(k)}
                onMouseLeave={() => setActive(null)}
                onFocus={() => setActive(k)}
                onBlur={() => setActive(null)}
                className={cn("rounded-control", active === k && "bg-ink/5")}
              >
                <th scope="row" className="py-1.5 pr-3 text-left font-normal">
                  <span
                    aria-hidden
                    className="mr-2 inline-block size-2.5 rounded-full align-middle"
                    style={{ background: stageColor(k) }}
                  />
                  {s}
                </th>
                <td className="num py-1.5 pr-3 text-right">{formatMinutes(st?.minutes ?? 0)}</td>
                <td className="num py-1.5 text-right text-ink-muted">
                  {formatPercent(share)}
                  <span className="sr-only">{k === 0 ? " of time in bed" : " of sleep"}</span>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="sr-only">
        Wake is shown as a share of time in bed; sleep stages as a share of total sleep time.
      </p>
    </div>
  );
}
