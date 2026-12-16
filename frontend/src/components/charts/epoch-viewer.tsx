"use client";

import { ChevronLeft, ChevronRight } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/panel";
import { useElementWidth } from "@/hooks/use-element-width";
import { ApiError, getEpoch, type EpochSignal } from "@/lib/api";
import { formatEpochTime, formatPercent } from "@/lib/format";
import { STAGES, stageColor, stageTextColor } from "@/lib/stages";
import { cn, tone } from "@/lib/utils";

const H = 180;
const LEFT = 44;

/** The selected 30 s of filtered EEG, plus the model's probabilities for it. */
export function EpochViewer({
  jobId,
  epoch,
  nEpochs,
  probabilities,
  expertStage,
  onSelect,
}: {
  jobId: string;
  epoch: number;
  nEpochs: number;
  probabilities: number[];
  expertStage: number | null;
  onSelect: (e: number) => void;
}) {
  const [ref, width] = useElementWidth<HTMLDivElement>();
  const cache = useRef(new Map<number, EpochSignal>());
  const [signal, setSignal] = useState<EpochSignal | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const hit = cache.current.get(epoch);
    if (hit) {
      setSignal(hit);
      setError(null);
      setLoading(false); // an aborted request for another epoch may have left this set
      return;
    }
    const ctrl = new AbortController();
    setLoading(true);
    setError(null); // show the loading state, not the previous epoch's error
    // Debounce so holding an arrow key doesn't fire a request per epoch.
    const t = setTimeout(() => {
      getEpoch(jobId, epoch, 100, ctrl.signal)
        .then((s) => {
          cache.current.set(epoch, s);
          setSignal(s);
          setError(null);
        })
        .catch((e: unknown) => {
          if (ctrl.signal.aborted) return;
          setError(
            e instanceof ApiError && e.status === 404
              ? "The raw signal for this night has expired. Run the analysis again to view it."
              : e instanceof ApiError
                ? e.message
                : "The EEG for this epoch could not be loaded.",
          );
        })
        .finally(() => {
          if (!ctrl.signal.aborted) setLoading(false);
        });
    }, 120);
    return () => {
      clearTimeout(t);
      ctrl.abort();
    };
  }, [jobId, epoch]);

  const top = probabilities.indexOf(Math.max(...probabilities));
  const plotW = Math.max(0, width - LEFT);

  let path = "";
  let lim = 50;
  if (signal && plotW > 0) {
    const s = signal.samples;
    const peak = s.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    lim = Math.max(50, Math.ceil(peak / 25) * 25);
    const k = (H / 2 - 4) / lim;
    path = s
      .map(
        (v, i) =>
          `${i ? "L" : "M"}${((i / (s.length - 1)) * plotW).toFixed(1)},${(H / 2 - v * k).toFixed(1)}`,
      )
      .join("");
  }

  return (
    <div>
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="font-semibold">
            Epoch {epoch + 1}{" "}
            <span className="num font-normal text-ink-muted">at {formatEpochTime(epoch)}</span>
          </h2>
          <p className="text-sm text-ink-muted">
            Predicted{" "}
            <span className="font-semibold" style={{ color: stageTextColor(top) }}>
              {STAGES[top]}
            </span>
            {expertStage != null && expertStage >= 0 && (
              <>
                , expert scored{" "}
                <span className="font-semibold" style={{ color: stageTextColor(expertStage) }}>
                  {STAGES[expertStage]}
                </span>
              </>
            )}
          </p>
        </div>
        <div className="flex gap-1">
          <Button
            variant="secondary"
            size="icon"
            onClick={() => onSelect(Math.max(0, epoch - 1))}
            disabled={epoch === 0}
            aria-label="Previous epoch"
          >
            <ChevronLeft aria-hidden />
          </Button>
          <Button
            variant="secondary"
            size="icon"
            onClick={() => onSelect(Math.min(nEpochs - 1, epoch + 1))}
            disabled={epoch === nEpochs - 1}
            aria-label="Next epoch"
          >
            <ChevronRight aria-hidden />
          </Button>
        </div>
      </div>

      <div ref={ref} className="relative mt-4">
        {!signal && !error && <Skeleton className="w-full" style={{ height: H }} />}
        {error && (
          <p
            role="alert"
            className="flex items-center text-sm text-danger"
            style={{ minHeight: H }}
          >
            {error}
          </p>
        )}
        {signal && !error && width > 0 && (
          <svg
            width={width}
            height={H + 20}
            role="img"
            aria-label={`Filtered EEG of epoch ${epoch + 1}, 30 seconds, range plus or minus ${lim} microvolts.`}
            className={cn("transition-opacity", loading && "opacity-50")}
          >
            <g transform={`translate(${LEFT},0)`}>
              {Array.from({ length: 31 }, (_, s) => (
                <line
                  key={s}
                  x1={(s / 30) * plotW}
                  x2={(s / 30) * plotW}
                  y1={0}
                  y2={H}
                  style={{ stroke: tone("line", s % 5 === 0 ? 0.2 : 0.07) }}
                />
              ))}
              <line
                x1={0}
                x2={plotW}
                y1={H / 2}
                y2={H / 2}
                style={{ stroke: tone("line", 0.15) }}
              />
              <path d={path} fill="none" strokeWidth={1.2} style={{ stroke: stageColor(top) }} />
              {[0, 5, 10, 15, 20, 25, 30].map((s) => (
                <text
                  key={s}
                  x={(s / 30) * plotW}
                  y={H + 15}
                  textAnchor={s === 0 ? "start" : s === 30 ? "end" : "middle"}
                  className="num text-xs"
                  style={{ fill: tone("ink-muted") }}
                >
                  {s} s
                </text>
              ))}
            </g>
            <text
              x={LEFT - 8}
              y={10}
              textAnchor="end"
              className="num text-xs"
              style={{ fill: tone("ink-muted") }}
            >
              +{lim}
            </text>
            <text
              x={LEFT - 8}
              y={H / 2}
              dy="0.35em"
              textAnchor="end"
              className="text-xs"
              style={{ fill: tone("ink-muted") }}
            >
              µV
            </text>
            <text
              x={LEFT - 8}
              y={H - 2}
              textAnchor="end"
              className="num text-xs"
              style={{ fill: tone("ink-muted") }}
            >
              -{lim}
            </text>
          </svg>
        )}
      </div>

      <h3 className="mt-6 text-sm font-semibold">Model probabilities for this epoch</h3>
      <dl className="mt-3 grid gap-2">
        {STAGES.map((s, k) => (
          <div key={s} className="grid grid-cols-[3rem_1fr_3rem] items-center gap-3 text-sm">
            <dt className={k === top ? "font-semibold" : "text-ink-muted"}>{s}</dt>
            <dd className="contents">
              <span className="h-2 rounded-full bg-ink/10" aria-hidden>
                <span
                  className="block h-full rounded-full transition-[width] duration-300"
                  style={{ width: `${probabilities[k] * 100}%`, background: stageColor(k) }}
                />
              </span>
              <span className="num text-right">{formatPercent(probabilities[k])}</span>
            </dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
