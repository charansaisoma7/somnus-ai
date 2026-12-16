"use client";

import { animate, useInView, useReducedMotion } from "framer-motion";
import { useEffect, useRef, useState } from "react";

import type { SleepStats } from "@/lib/api";
import { formatMinutes, formatPercent } from "@/lib/format";

/** Counts up to `value` once when scrolled into view (skipped for reduced motion). */
function CountUp({ value, format }: { value: number | null; format: (v: number) => string }) {
  const ref = useRef<HTMLSpanElement>(null);
  const inView = useInView(ref, { once: true });
  const reduce = useReducedMotion();
  const [shown, setShown] = useState<number | null>(reduce ? value : 0);

  useEffect(() => {
    if (value == null || reduce) {
      setShown(value);
      return;
    }
    if (!inView) return;
    const controls = animate(0, value, {
      duration: 1.1,
      ease: [0.2, 0.8, 0.2, 1],
      onUpdate: setShown,
    });
    return () => controls.stop();
  }, [value, inView, reduce]);

  return (
    <span ref={ref} className="num">
      {/* Screen readers get the final value, not the animation. */}
      <span aria-hidden>{shown == null ? "n/a" : format(shown)}</span>
      <span className="sr-only">{value == null ? "not available" : format(value)}</span>
    </span>
  );
}

export function StatCards({ stats }: { stats: SleepStats }) {
  const cards: {
    label: string;
    value: number | null;
    format: (v: number) => string;
    note: string;
  }[] = [
    {
      label: "Total sleep time",
      value: stats.total_sleep_time_min,
      format: formatMinutes,
      note: `of ${formatMinutes(stats.time_in_bed_min)} recorded`,
    },
    {
      label: "Sleep efficiency",
      value: stats.sleep_efficiency_pct,
      format: (v) => `${Math.round(v)}%`,
      note: "Time asleep divided by time recorded",
    },
    {
      label: "Fell asleep after",
      value: stats.sleep_onset_latency_min,
      format: formatMinutes,
      note: "Sleep onset latency, from the start of the recording",
    },
    {
      label: "First REM",
      value: stats.rem_latency_min,
      format: formatMinutes,
      note:
        stats.rem_latency_min == null
          ? "No REM sleep was scored this night"
          : "after falling asleep",
    },
    {
      label: "Awake after falling asleep",
      value: stats.waso_min,
      format: formatMinutes,
      note: `${stats.awakenings} awakening${stats.awakenings === 1 ? "" : "s"}, ${stats.stage_transitions} stage changes`,
    },
    {
      label: "Average model confidence",
      value: stats.mean_confidence,
      format: (v) => formatPercent(v),
      note: `${stats.low_confidence_epochs} epochs below 50%`,
    },
  ];
  return (
    <dl className="grid grid-cols-1 gap-4 min-[420px]:grid-cols-2 lg:grid-cols-3">
      {cards.map((c) => (
        <div key={c.label} className="glass flex flex-col rounded-panel p-4 sm:p-6">
          <dt className="text-sm text-ink-muted">{c.label}</dt>
          <dd className="display mt-2 text-2xl text-ink">
            <CountUp value={c.value} format={c.format} />
          </dd>
          <dd className="mt-1 text-sm text-ink-muted">{c.note}</dd>
        </div>
      ))}
    </dl>
  );
}
