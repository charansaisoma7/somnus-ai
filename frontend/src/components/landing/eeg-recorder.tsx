"use client";

import { useReducedMotion } from "framer-motion";
import { Pause, Play } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/panel";
import { cssRgb, useElementWidth, useThemeVersion } from "@/hooks/use-element-width";
import { formatMinutes } from "@/lib/format";
import { modeFilter, toRuns } from "@/lib/hypnogram";
import { HYPNOGRAM_ORDER, STAGES, stageColor, stageTextColor, type Stage } from "@/lib/stages";

interface StageEeg {
  source: string;
  sfreq: number;
  unit: string;
  expert_hypnogram: number[];
  examples: { stage: Stage; epoch: number; caption: string; samples: number[] }[];
}

const NIGHT_LOOP_SEC = 48; // a whole night per loop
const VISIBLE_SEC = 8; // seconds of EEG on screen
const SPEED = 1.5; // EEG plays 1.5x faster than real time
const UV_RANGE = 70; // +/- uV mapped to the canvas height
const FADE = 25; // samples of cross-fade when the stage changes
const KEYS = ["wake", "n1", "n2", "n3", "rem"];

export function EegRecorder() {
  const [data, setData] = useState<StageEeg | null>(null);
  const [failed, setFailed] = useState(false);
  const reduce = useReducedMotion();

  useEffect(() => {
    fetch("/data/stage-eeg.json")
      .then((r) => (r.ok ? r.json() : Promise.reject(r.status)))
      .then(setData)
      .catch(() => setFailed(true));
  }, []);

  if (failed) {
    return (
      <p className="text-sm text-ink-muted">
        The example EEG could not be loaded. Reload the page to try again.
      </p>
    );
  }
  if (!data) return <Skeleton className="h-[220px] w-full sm:h-[260px]" />;
  return reduce ? <StaticStages data={data} /> : <LiveRecorder data={data} />;
}

function LiveRecorder({ data }: { data: StageEeg }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const cursorRef = useRef<SVGLineElement>(null);
  const [wrapRef, width] = useElementWidth<HTMLDivElement>();
  const theme = useThemeVersion();
  const [playing, setPlaying] = useState(true);
  const [visible, setVisible] = useState(true);
  const [stage, setStage] = useState(0);

  // Smooth the expert hypnogram so the trace doesn't flicker on 30 s blips.
  const smooth = useMemo(() => modeFilter(data.expert_hypnogram, 9), [data]);
  const examples = useMemo(
    () => STAGES.map((s) => data.examples.find((e) => e.stage === s)!.samples),
    [data],
  );

  // Pause when scrolled out of view or the tab is hidden.
  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const io = new IntersectionObserver(([e]) => setVisible(e.isIntersecting));
    io.observe(el);
    const onVis = () => setVisible(document.visibilityState === "visible");
    document.addEventListener("visibilitychange", onVis);
    return () => {
      io.disconnect();
      document.removeEventListener("visibilitychange", onVis);
    };
  }, [wrapRef]);

  // Animation state survives pauses and resizes.
  const state = useRef({
    night: 0,
    pending: 0,
    current: smooth[0] ?? 0,
    fadeFrom: -1,
    fadeLeft: 0,
    ptr: [0, 0, 0, 0, 0],
    vals: new Float32Array(Math.round(VISIBLE_SEC * data.sfreq)),
    stg: new Int8Array(Math.round(VISIBLE_SEC * data.sfreq)).fill(smooth[0] ?? 0),
  });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || width === 0) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const height = canvas.clientHeight;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const colors = KEYS.map((k) => cssRgb(`stage-${k}`));
    const muted = cssRgb("ink-muted", 0.8);
    const grid = cssRgb("line", 0.08);
    const font = getComputedStyle(document.body).fontFamily;
    const s = state.current;
    const n = s.vals.length;
    const nEpochs = smooth.length;

    const nextSample = () => {
      const st = s.current;
      const ex = examples[st];
      s.ptr[st] = (s.ptr[st] + 1) % ex.length;
      let v = ex[s.ptr[st]];
      if (s.fadeLeft > 0 && s.fadeFrom >= 0) {
        const old = examples[s.fadeFrom];
        s.ptr[s.fadeFrom] = (s.ptr[s.fadeFrom] + 1) % old.length;
        const f = s.fadeLeft / FADE;
        v = v * (1 - f) + old[s.ptr[s.fadeFrom]] * f;
        s.fadeLeft--;
      }
      s.vals.copyWithin(0, 1);
      s.stg.copyWithin(0, 1);
      s.vals[n - 1] = v;
      s.stg[n - 1] = st;
    };

    const draw = () => {
      ctx.clearRect(0, 0, width, height);
      const mid = height / 2;
      const k = (height / 2 - 8) / UV_RANGE;
      // 1 s grid, like EEG paper
      ctx.strokeStyle = grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let t = 1; t < VISIBLE_SEC; t++) {
        const x = Math.round((t / VISIBLE_SEC) * width) + 0.5;
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
      }
      ctx.stroke();
      // Trace, one path per run of the same stage
      ctx.lineWidth = 1.6;
      ctx.lineJoin = "round";
      let i = 0;
      while (i < n) {
        const st = s.stg[i];
        ctx.strokeStyle = colors[st];
        ctx.beginPath();
        ctx.moveTo((i / (n - 1)) * width, mid - s.vals[i] * k);
        let j = i + 1;
        while (j < n && s.stg[j] === st) {
          ctx.lineTo((j / (n - 1)) * width, mid - s.vals[j] * k);
          j++;
        }
        if (j < n) ctx.lineTo((j / (n - 1)) * width, mid - s.vals[j] * k);
        ctx.stroke();
        i = j;
      }
      // Scale bars: 50 uV and 1 s
      const bar = 50 * k;
      ctx.strokeStyle = muted;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(12, height - 12 - bar);
      ctx.lineTo(12, height - 12);
      ctx.lineTo(12 + width / VISIBLE_SEC, height - 12);
      ctx.stroke();
      ctx.fillStyle = muted;
      ctx.font = `12px ${font}`;
      ctx.fillText("50 µV", 18, height - 16 - bar + 10);
      ctx.fillText("1 s", 18 + width / VISIBLE_SEC, height - 8);
    };

    if (!s.vals.some((v) => v !== 0)) for (let i = 0; i < n; i++) nextSample();

    let raf = 0;
    let last = performance.now();
    const frame = (now: number) => {
      // The first rAF timestamp can precede `last`; never step backwards.
      const dt = Math.min(0.1, Math.max(0, (now - last) / 1000));
      last = now;
      s.night = (s.night + (dt / NIGHT_LOOP_SEC) * nEpochs) % nEpochs;
      const want = smooth[Math.floor(s.night)] ?? s.current;
      if (want !== s.current) {
        s.fadeFrom = s.current;
        s.fadeLeft = FADE;
        s.current = want;
        setStage(want);
      }
      s.pending += dt * data.sfreq * SPEED;
      while (s.pending >= 1) {
        nextSample();
        s.pending -= 1;
      }
      draw();
      cursorRef.current?.setAttribute("x1", String((s.night / nEpochs) * 1000));
      cursorRef.current?.setAttribute("x2", String((s.night / nEpochs) * 1000));
      raf = requestAnimationFrame(frame);
    };

    draw();
    if (playing && visible) raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [width, theme, playing, visible, smooth, examples, data.sfreq]);

  const ex = data.examples[stage] ?? data.examples[0];
  return (
    <figure ref={wrapRef} className="w-full">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <p className="min-h-[1.75rem] text-lg" aria-hidden="true">
          <span className="font-semibold" style={{ color: stageTextColor(stage) }}>
            {ex.stage}
          </span>{" "}
          <span className="text-ink-muted">{ex.caption}</span>
        </p>
        <Button
          variant="ghost"
          size="sm"
          onClick={() => setPlaying((p) => !p)}
          aria-pressed={!playing}
        >
          {playing ? <Pause aria-hidden /> : <Play aria-hidden />}
          {playing ? "Pause" : "Play"}
        </Button>
      </div>
      <canvas
        ref={canvasRef}
        className="mt-2 block h-[150px] w-full sm:h-[180px]"
        role="img"
        aria-label="Animated EEG trace. As a cursor moves through a real night of expert-scored sleep, the trace switches to a real 30-second recording of each stage: alpha waves in wake, slower theta in N1, spindles in N2, large delta waves in N3 and low-voltage waves in REM."
      />
      <NightRibbon hyp={data.expert_hypnogram} cursorRef={cursorRef} />
      <figcaption className="mt-3 text-sm text-ink-muted">
        Real Fpz-Cz EEG and expert scoring from {data.source.split(",")[0]}, a person the model
        never saw in training. The trace plays at 1.5x speed and the whole night is compressed into{" "}
        {NIGHT_LOOP_SEC} seconds.
      </figcaption>
    </figure>
  );
}

function NightRibbon({
  hyp,
  cursorRef,
}: {
  hyp: number[];
  cursorRef?: React.RefObject<SVGLineElement>;
}) {
  const runs = useMemo(() => toRuns(hyp).filter((r) => r.stage >= 0), [hyp]);
  const n = hyp.length;
  const rowH = 12;
  const hours = Math.floor((n * 30) / 3600);
  return (
    <div className="mt-4">
      <div className="flex gap-3">
        <div
          className="flex w-8 shrink-0 flex-col justify-between text-xs leading-none text-ink-muted"
          aria-hidden
        >
          {HYPNOGRAM_ORDER.map((s) => (
            <span key={s} className="flex h-3 items-center">
              {s}
            </span>
          ))}
        </div>
        <svg
          viewBox={`0 0 1000 ${rowH * 5}`}
          preserveAspectRatio="none"
          className="h-[60px] w-full"
          role="img"
          aria-label={`Expert hypnogram of the same night, ${formatMinutes((n * 30) / 60)} long.`}
        >
          {runs.map((r) => {
            const row = HYPNOGRAM_ORDER.indexOf(STAGES[r.stage]);
            return (
              <rect
                key={r.start}
                x={(r.start / n) * 1000}
                width={Math.max(((r.end - r.start) / n) * 1000, 0.8)}
                y={row * rowH + 3}
                height={rowH - 6}
                rx={1}
                style={{ fill: stageColor(r.stage) }}
              />
            );
          })}
          {cursorRef && (
            <line
              ref={cursorRef}
              x1={0}
              x2={0}
              y1={0}
              y2={rowH * 5}
              className="stroke-ink"
              strokeWidth={1.5}
              vectorEffect="non-scaling-stroke"
            />
          )}
        </svg>
      </div>
      <div className="relative ml-[2.75rem] mt-1 h-4 text-xs text-ink-muted" aria-hidden>
        {Array.from({ length: hours + 1 }, (_, h) => (
          <span
            key={h}
            className={`num absolute -translate-x-1/2 whitespace-nowrap first:translate-x-0 last:-translate-x-full ${h % 2 ? "hidden sm:inline" : ""}`}
            style={{ left: `${((h * 120) / n) * 100}%` }}
          >
            {h} h
          </span>
        ))}
      </div>
    </div>
  );
}

/** Reduced-motion version: the five stages as small multiples. */
function StaticStages({ data }: { data: StageEeg }) {
  const pts = Math.round(VISIBLE_SEC * data.sfreq);
  return (
    <figure>
      <ul className="space-y-3">
        {data.examples.map((ex, k) => {
          const d = ex.samples
            .slice(0, pts)
            .map(
              (v, i) =>
                `${i ? "L" : "M"}${((i / (pts - 1)) * 1000).toFixed(1)},${(40 - (v / UV_RANGE) * 36).toFixed(1)}`,
            )
            .join("");
          return (
            <li key={ex.stage} className="grid gap-x-4 sm:grid-cols-[12rem_1fr] sm:items-center">
              <p className="text-sm">
                <span className="font-semibold" style={{ color: stageTextColor(k) }}>
                  {ex.stage}
                </span>{" "}
                <span className="text-ink-muted">{ex.caption}</span>
              </p>
              <svg
                viewBox="0 0 1000 80"
                preserveAspectRatio="none"
                className="h-14 w-full"
                aria-hidden
              >
                <path
                  d={d}
                  fill="none"
                  strokeWidth={1.4}
                  vectorEffect="non-scaling-stroke"
                  style={{ stroke: stageColor(k) }}
                />
              </svg>
            </li>
          );
        })}
      </ul>
      <NightRibbon hyp={data.expert_hypnogram} />
      <figcaption className="mt-3 text-sm text-ink-muted">
        Eight seconds of real Fpz-Cz EEG per stage and the expert hypnogram of the same night, from{" "}
        {data.source.split(",")[0]}, a person the model never saw in training.
      </figcaption>
    </figure>
  );
}
