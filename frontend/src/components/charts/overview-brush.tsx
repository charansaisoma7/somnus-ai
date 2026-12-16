"use client";

import { brushX, type BrushBehavior, type D3BrushEvent } from "d3-brush";
import { select } from "d3-selection";
import { useEffect, useMemo, useRef } from "react";

import { useElementWidth } from "@/hooks/use-element-width";
import { toRuns } from "@/lib/hypnogram";
import { stageColor } from "@/lib/stages";

const LEFT = 56;
const RIGHT = 8;
const H = 28;

/** Whole-night strip with a brush; dragging selects the zoomed window. */
export function OverviewBrush({
  hypnogram,
  domain,
  onDomain,
}: {
  hypnogram: number[];
  domain: [number, number];
  onDomain: (d: [number, number]) => void;
}) {
  const [ref, width] = useElementWidth<HTMLDivElement>();
  const gRef = useRef<SVGGElement>(null);
  const brushRef = useRef<BrushBehavior<unknown> | null>(null);
  const n = hypnogram.length;
  const plotW = Math.max(0, width - LEFT - RIGHT);
  const runs = useMemo(() => toRuns(hypnogram), [hypnogram]);
  const onDomainRef = useRef(onDomain);
  onDomainRef.current = onDomain;

  useEffect(() => {
    if (!gRef.current || plotW <= 0) return;
    const brush = brushX<unknown>()
      .extent([
        [0, 0],
        [plotW, H],
      ])
      .on("end", (e: D3BrushEvent<unknown>) => {
        if (!e.sourceEvent) return; // programmatic move
        const sel = e.selection as [number, number] | null;
        if (!sel) {
          onDomainRef.current([0, n]);
          return;
        }
        const a = Math.max(0, Math.floor((sel[0] / plotW) * n));
        const b = Math.min(n, Math.max(a + 10, Math.ceil((sel[1] / plotW) * n)));
        onDomainRef.current([a, b]);
      });
    brushRef.current = brush;
    const g = select(gRef.current);
    g.call(brush);
    g.selectAll(".selection").attr("rx", 4);
    return () => {
      g.on(".brush", null);
    };
  }, [plotW, n]);

  // Keep the brush in sync with zoom changes made elsewhere.
  useEffect(() => {
    if (!gRef.current || !brushRef.current || plotW <= 0) return;
    const whole = domain[0] === 0 && domain[1] === n;
    select(gRef.current).call(
      brushRef.current.move as never,
      whole ? null : [(domain[0] / n) * plotW, (domain[1] / n) * plotW],
    );
  }, [domain, n, plotW]);

  return (
    <div ref={ref} className="overview-brush">
      {width > 0 && (
        <svg width={width} height={H} aria-hidden>
          <g transform={`translate(${LEFT},0)`}>
            {runs
              .filter((r) => r.stage >= 0)
              .map((r) => (
                <rect
                  key={r.start}
                  x={(r.start / n) * plotW}
                  width={Math.max(0.6, ((r.end - r.start) / n) * plotW)}
                  height={H}
                  style={{ fill: stageColor(r.stage, 0.55) }}
                />
              ))}
            <g ref={gRef} />
          </g>
        </svg>
      )}
    </div>
  );
}
