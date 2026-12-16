"use client";

import { scaleLinear } from "d3-scale";
import { useId, useMemo, useState } from "react";

import { useElementWidth } from "@/hooks/use-element-width";
import { formatEpochTime, formatPercent } from "@/lib/format";
import { clipRuns, epochAtX, niceTicks, toRuns, type Run } from "@/lib/hypnogram";
import { tone } from "@/lib/utils";
import { HYPNOGRAM_ORDER, STAGES, stageColor, stageTextColor } from "@/lib/stages";

const LEFT = 56; // room for row labels
const RIGHT = 8;
const ROW = 34;
const BAR = 10;

interface Props {
  hypnogram: number[];
  confidence: number[];
  envelope: { points_per_epoch: number; min: number[]; max: number[] };
  expert?: number[] | null;
  domain: [number, number];
  selected: number;
  onSelect: (epoch: number) => void;
  analysisWindow: [number, number] | null;
}

const ticksLabel = (epoch: number) => formatEpochTime(epoch).slice(0, -3); // h:mm

/**
 * The night at a glance: predicted hypnogram, confidence strip, EEG amplitude
 * envelope and (for the demo night) the expert hypnogram, sharing one time
 * axis. Pointer hover shows a tooltip; click or arrow keys select an epoch.
 */
export function NightChart({
  hypnogram,
  confidence,
  envelope,
  expert,
  domain,
  selected,
  onSelect,
  analysisWindow,
}: Props) {
  const [ref, width] = useElementWidth<HTMLDivElement>();
  const clipId = useId().replace(/:/g, "");
  const [hover, setHover] = useState<number | null>(null);
  const [from, to] = domain;
  const n = hypnogram.length;
  const plotW = Math.max(0, width - LEFT - RIGHT);
  const x = useMemo(() => scaleLinear().domain([from, to]).range([0, plotW]), [from, to, plotW]);
  const runs = useMemo(() => toRuns(hypnogram), [hypnogram]);
  const expertRuns = useMemo(() => (expert ? toRuns(expert) : null), [expert]);
  const visible = clipRuns(runs, from, to);

  const ticks = useMemo(() => niceTicks(from, to, plotW), [from, to, plotW]);

  const rowY = (stage: number) => HYPNOGRAM_ORDER.indexOf(STAGES[stage]) * ROW + ROW / 2;
  const mainH = ROW * 5;

  const pick = (clientX: number, rect: DOMRect) =>
    epochAtX(clientX - rect.left - LEFT, plotW, from, to);

  const onKey = (e: React.KeyboardEvent) => {
    const step: Record<string, number> = {
      ArrowRight: 1,
      ArrowLeft: -1,
      PageUp: 10,
      PageDown: -10,
      ArrowUp: 10,
      ArrowDown: -10,
    };
    if (e.key in step) onSelect(Math.min(n - 1, Math.max(0, selected + step[e.key])));
    else if (e.key === "Home") onSelect(0);
    else if (e.key === "End") onSelect(n - 1);
    else return;
    e.preventDefault();
  };

  const epochW = Math.max(1.5, x(from + 1) - x(from));
  const cursor = hover ?? selected;
  const showTooltip = hover != null && hover >= from && hover < to;
  const selVisible = selected >= from && selected < to;

  return (
    <div
      ref={ref}
      tabIndex={0}
      role="slider"
      aria-label="Selected 30-second epoch. Use arrow keys to move, Page Up and Page Down to jump 5 minutes."
      aria-valuemin={0}
      aria-valuemax={n - 1}
      aria-valuenow={selected}
      aria-valuetext={`Epoch ${selected + 1} of ${n}, ${formatEpochTime(selected)} into the recording, predicted ${STAGES[hypnogram[selected]]}, ${formatPercent(confidence[selected])} confidence`}
      onKeyDown={onKey}
      onPointerMove={(e) => setHover(pick(e.clientX, e.currentTarget.getBoundingClientRect()))}
      onPointerLeave={() => setHover(null)}
      onClick={(e) => onSelect(pick(e.clientX, e.currentTarget.getBoundingClientRect()))}
      className="relative cursor-crosshair select-none rounded-control"
    >
      {width > 0 && (
        <>
          <Lane label="Predicted stages" first>
            <svg width={width} height={mainH + 22} aria-hidden>
              <defs>
                <clipPath id={clipId}>
                  <rect
                    x={0}
                    y={0}
                    width={plotW}
                    height={mainH}
                    className="origin-left animate-[reveal_1.8s_cubic-bezier(0.4,0,0.2,1)_both]"
                  />
                </clipPath>
              </defs>
              {HYPNOGRAM_ORDER.map((s, i) => (
                <g key={s}>
                  <text
                    x={LEFT - 10}
                    y={i * ROW + ROW / 2}
                    dy="0.35em"
                    textAnchor="end"
                    className="text-xs"
                    style={{ fill: tone("ink-muted") }}
                  >
                    {s}
                  </text>
                  <line
                    x1={LEFT}
                    x2={LEFT + plotW}
                    y1={i * ROW + ROW / 2}
                    y2={i * ROW + ROW / 2}
                    style={{ stroke: tone("line", 0.1) }}
                  />
                </g>
              ))}
              <g transform={`translate(${LEFT},0)`}>
                <WindowShade window={analysisWindow} x={x} from={from} to={to} height={mainH} />
                <g clipPath={`url(#${clipId})`}>
                  <Steps runs={visible} x={x} rowY={rowY} />
                </g>
                {selVisible && (
                  <rect
                    x={x(selected)}
                    width={epochW}
                    y={0}
                    height={mainH}
                    style={{ fill: tone("ink", 0.15) }}
                  />
                )}
                {showTooltip && (
                  <line
                    x1={x(hover) + epochW / 2}
                    x2={x(hover) + epochW / 2}
                    y1={0}
                    y2={mainH}
                    style={{ stroke: tone("ink", 0.6) }}
                  />
                )}
                {ticks.map((t) => (
                  <text
                    key={t}
                    x={x(t)}
                    y={mainH + 16}
                    textAnchor={x(t) < 16 ? "start" : x(t) > plotW - 16 ? "end" : "middle"}
                    className="num text-xs"
                    style={{ fill: tone("ink-muted") }}
                  >
                    {ticksLabel(t)}
                  </text>
                ))}
              </g>
            </svg>
          </Lane>

          <Lane label="Model confidence (faded = less sure)">
            <svg width={width} height={14} aria-hidden>
              <g transform={`translate(${LEFT},0)`}>
                <ConfidenceStrip
                  hyp={hypnogram}
                  confidence={confidence}
                  x={x}
                  from={from}
                  to={to}
                />
                {selVisible && (
                  <rect
                    x={x(selected)}
                    width={epochW}
                    height={14}
                    style={{ fill: tone("ink", 0.25) }}
                  />
                )}
              </g>
            </svg>
          </Lane>

          <Lane label="EEG amplitude">
            <svg width={width} height={44} aria-hidden>
              <g transform={`translate(${LEFT},0)`}>
                <Envelope envelope={envelope} x={x} from={from} to={to} height={44} />
                {selVisible && (
                  <rect
                    x={x(selected)}
                    width={epochW}
                    height={44}
                    style={{ fill: tone("ink", 0.15) }}
                  />
                )}
              </g>
            </svg>
          </Lane>

          {expertRuns && (
            <Lane label="Expert scoring">
              <svg width={width} height={ROW * 2.5} aria-hidden>
                {HYPNOGRAM_ORDER.map((s, i) => (
                  <text
                    key={s}
                    x={LEFT - 10}
                    y={i * ROW * 0.5 + ROW * 0.25}
                    dy="0.35em"
                    textAnchor="end"
                    className="text-[10px]"
                    style={{ fill: tone("ink-muted") }}
                  >
                    {s}
                  </text>
                ))}
                <g transform={`translate(${LEFT},0)`}>
                  <Steps
                    runs={clipRuns(expertRuns, from, to).filter((r) => r.stage >= 0)}
                    x={x}
                    rowY={(s) => HYPNOGRAM_ORDER.indexOf(STAGES[s]) * ROW * 0.5 + ROW * 0.25}
                    bar={5}
                  />
                  {selVisible && (
                    <rect
                      x={x(selected)}
                      width={epochW}
                      height={ROW * 2.5}
                      style={{ fill: tone("ink", 0.15) }}
                    />
                  )}
                </g>
              </svg>
            </Lane>
          )}

          {showTooltip && (
            <div
              role="presentation"
              className="glass glass-solid pointer-events-none absolute top-0 z-10 rounded-control px-3 py-2 text-sm shadow-lg"
              style={{
                left: Math.min(Math.max(LEFT + x(hover) + 12, 0), width - 180),
              }}
            >
              <p>
                <span className="font-semibold" style={{ color: stageTextColor(hypnogram[hover]) }}>
                  {STAGES[hypnogram[hover]]}
                </span>
                , {formatPercent(confidence[hover])} confidence
              </p>
              {expert && expert[hover] >= 0 && (
                <p className="text-ink-muted">Expert: {STAGES[expert[hover]]}</p>
              )}
              <p className="num text-ink-muted">{formatEpochTime(hover)} into the night</p>
            </div>
          )}
        </>
      )}
      {width === 0 && <div className="h-[340px]" />}
      <span className="sr-only">Cursor at epoch {cursor + 1}</span>
    </div>
  );
}

function Lane({
  label,
  children,
  first,
}: {
  label: string;
  children: React.ReactNode;
  first?: boolean;
}) {
  return (
    <div className={first ? "" : "mt-3"}>
      {!first && <p className="mb-1 pl-14 text-xs text-ink-muted">{label}</p>}
      {children}
    </div>
  );
}

type Scale = (v: number) => number;

function Steps({
  runs,
  x,
  rowY,
  bar = BAR,
}: {
  runs: Run[];
  x: Scale;
  rowY: (stage: number) => number;
  bar?: number;
}) {
  let connectors = "";
  for (let i = 1; i < runs.length; i++) {
    if (runs[i].start !== runs[i - 1].end) continue;
    const xx = x(runs[i].start);
    connectors += `M${xx},${rowY(runs[i - 1].stage)}V${rowY(runs[i].stage)}`;
  }
  return (
    <>
      <path d={connectors} style={{ stroke: tone("ink", 0.25) }} strokeWidth={1} fill="none" />
      {runs.map((r) => (
        <rect
          key={`${r.start}-${r.stage}`}
          x={x(r.start)}
          width={Math.max(1, x(r.end) - x(r.start))}
          y={rowY(r.stage) - bar / 2}
          height={bar}
          rx={Math.min(bar / 2, 3)}
          style={{ fill: stageColor(r.stage) }}
        />
      ))}
    </>
  );
}

function ConfidenceStrip({
  hyp,
  confidence,
  x,
  from,
  to,
}: {
  hyp: number[];
  confidence: number[];
  x: Scale;
  from: number;
  to: number;
}) {
  const w = Math.max(1, x(from + 1) - x(from)) + 0.5;
  const cells = [];
  for (let i = from; i < to; i++) {
    cells.push(
      <rect
        key={i}
        x={x(i)}
        width={w}
        height={14}
        style={{ fill: stageColor(hyp[i], 0.15 + 0.85 * Math.max(0, (confidence[i] - 0.2) / 0.8)) }}
      />,
    );
  }
  return <>{cells}</>;
}

function Envelope({
  envelope,
  x,
  from,
  to,
  height,
}: {
  envelope: Props["envelope"];
  x: Scale;
  from: number;
  to: number;
  height: number;
}) {
  const p = envelope.points_per_epoch;
  const lo = from * p;
  const hi = to * p;
  let peak = 1;
  for (let i = lo; i < hi; i++)
    peak = Math.max(peak, Math.abs(envelope.min[i]), Math.abs(envelope.max[i]));
  const lim = Math.min(peak, 150);
  const y = (v: number) => height / 2 - (Math.max(-lim, Math.min(lim, v)) / lim) * (height / 2 - 1);
  // Downsample to about one point per pixel
  const stride = Math.max(1, Math.floor((hi - lo) / Math.max(1, x(to) - x(from))));
  let top = "";
  let bottom = "";
  for (let i = lo; i < hi; i += stride) {
    let mx = -Infinity;
    let mn = Infinity;
    for (let j = i; j < Math.min(hi, i + stride); j++) {
      mx = Math.max(mx, envelope.max[j]);
      mn = Math.min(mn, envelope.min[j]);
    }
    const xx = x(i / p).toFixed(1);
    top += `${top ? "L" : "M"}${xx},${y(mx).toFixed(1)}`;
    bottom = `L${xx},${y(mn).toFixed(1)}` + bottom;
  }
  return <path d={`${top}${bottom}Z`} style={{ fill: tone("ink", 0.35) }} />;
}

function WindowShade({
  window: win,
  x,
  from,
  to,
  height,
}: {
  window: [number, number] | null;
  x: Scale;
  from: number;
  to: number;
  height: number;
}) {
  if (!win) return null;
  const [a, b] = win;
  return (
    <>
      {a > from && (
        <rect
          x={0}
          width={x(Math.min(a, to))}
          height={height}
          style={{ fill: tone("ink", 0.05) }}
        />
      )}
      {b < to && (
        <rect
          x={x(Math.max(b, from))}
          width={x(to) - x(Math.max(b, from))}
          height={height}
          style={{ fill: tone("ink", 0.05) }}
        />
      )}
    </>
  );
}
