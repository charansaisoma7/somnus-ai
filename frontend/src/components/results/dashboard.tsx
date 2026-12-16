"use client";

import { Download, FileText, LoaderCircle, Maximize2, ZoomIn } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { EpochViewer } from "@/components/charts/epoch-viewer";
import { NightChart } from "@/components/charts/night-chart";
import { OverviewBrush } from "@/components/charts/overview-brush";
import { StageDonut } from "@/components/charts/stage-donut";
import { StatCards } from "@/components/results/stat-cards";
import { Button } from "@/components/ui/button";
import { Panel, PanelTitle, Skeleton } from "@/components/ui/panel";
import type { AnalysisResult } from "@/lib/api";
import { exportPdf, exportPng } from "@/lib/export";
import { formatEpochTime, formatMinutes, formatNumber, formatPercent } from "@/lib/format";
import { windowAround } from "@/lib/hypnogram";
import { STAGES, stageColor } from "@/lib/stages";

/** A sensible first epoch to show: the middle of the first long N2 run. */
function initialEpoch(hyp: number[]): number {
  let start = -1;
  for (let i = 0; i < hyp.length; i++) {
    if (hyp[i] === 2) {
      if (start < 0) start = i;
      if (i - start >= 10) return start + 5;
    } else start = -1;
  }
  return Math.floor(hyp.length / 2);
}

export function Dashboard({ result }: { result: AnalysisResult }) {
  const n = result.hypnogram.length;
  const [selected, setSelected] = useState(() => initialEpoch(result.hypnogram));
  const [domain, setDomain] = useState<[number, number]>([0, n]);
  const [exporting, setExporting] = useState<"png" | "pdf" | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);
  // Mount the lower half one frame later so the header and hypnogram paint first.
  const [lower, setLower] = useState(false);
  useEffect(() => {
    const show = () => setLower(true);
    const raf = requestAnimationFrame(show);
    const timer = setTimeout(show, 50); // rAF never fires in a background tab
    return () => {
      cancelAnimationFrame(raf);
      clearTimeout(timer);
    };
  }, []);
  const reportRef = useRef<HTMLDivElement>(null);
  const { stats, recording } = result;

  const select = useCallback(
    (e: number) => {
      setSelected(e);
      // Keep keyboard selection inside the zoomed window.
      setDomain(([a, b]) => (e >= a && e < b ? [a, b] : windowAround(e, b - a, n)));
    },
    [n],
  );

  const analysisWindow = useMemo<[number, number] | null>(
    () => (stats.auto_trimmed ? [stats.analysis_start_epoch, stats.analysis_end_epoch] : null),
    [stats],
  );

  const runExport = async (kind: "png" | "pdf") => {
    if (!reportRef.current) return;
    setExporting(kind);
    setExportError(null);
    try {
      if (kind === "png") await exportPng(reportRef.current, recording.filename);
      else await exportPdf(reportRef.current, recording.filename, result.disclaimer);
    } catch (e) {
      console.error("Export failed", e);
      setExportError("The export could not be created. Try again, or use your browser's print.");
    } finally {
      setExporting(null);
    }
  };

  const zoomed = domain[0] !== 0 || domain[1] !== n;

  return (
    <div ref={reportRef} className="container pt-8 sm:pt-12">
      <div className="flex flex-wrap items-end justify-between gap-6">
        <div className="min-w-0">
          <h1 className="display break-words text-3xl sm:text-4xl">{recording.filename}</h1>
          <p className="mt-2 text-ink-muted">
            {formatMinutes(recording.duration_min)} of {recording.channel}, {n.toLocaleString("en")}{" "}
            epochs, scored by {result.model.name} {result.model.version}
          </p>
        </div>
        <div className="flex flex-wrap gap-2" data-no-export>
          <Button variant="secondary" onClick={() => runExport("png")} disabled={exporting != null}>
            {exporting === "png" ? (
              <LoaderCircle aria-hidden className="animate-spin" />
            ) : (
              <Download aria-hidden />
            )}
            Save as PNG
          </Button>
          <Button variant="secondary" onClick={() => runExport("pdf")} disabled={exporting != null}>
            {exporting === "pdf" ? (
              <LoaderCircle aria-hidden className="animate-spin" />
            ) : (
              <FileText aria-hidden />
            )}
            Save as PDF
          </Button>
        </div>
      </div>
      {exportError && (
        <p role="alert" className="mt-3 text-sm text-danger" data-no-export>
          {exportError}
        </p>
      )}

      {stats.auto_trimmed && (
        <p className="mt-6 max-w-prose rounded-control border border-stage-wake/40 bg-stage-wake/10 px-4 py-3 text-sm">
          This recording is {formatMinutes(recording.duration_min)} long, so the statistics cover
          the main sleep period only: {formatEpochTime(stats.analysis_start_epoch)} to{" "}
          {formatEpochTime(stats.analysis_end_epoch)} into the recording. The shaded parts of the
          hypnogram are outside it.
        </p>
      )}

      <Panel as="section" className="mt-8" aria-labelledby="night-title">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <PanelTitle id="night-title">The night, every 30 seconds</PanelTitle>
            <p className="text-sm text-ink-muted">
              Hover for details, click an epoch to see its EEG, drag on the strip below to zoom.
            </p>
          </div>
          <div className="-ml-3 flex flex-wrap gap-2 sm:ml-0" data-no-export>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setDomain(windowAround(selected, 120, n))}
              disabled={n <= 120}
            >
              <ZoomIn aria-hidden />
              Zoom to 1 h around epoch
            </Button>
            <Button variant="ghost" size="sm" onClick={() => setDomain([0, n])} disabled={!zoomed}>
              <Maximize2 aria-hidden />
              Whole night
            </Button>
          </div>
        </div>
        <div className="mt-6">
          <NightChart
            hypnogram={result.hypnogram}
            confidence={result.confidence}
            envelope={result.eeg_overview}
            expert={result.expert_hypnogram}
            domain={domain}
            selected={selected}
            onSelect={select}
            analysisWindow={analysisWindow}
          />
        </div>
        <div className="mt-4" data-no-export>
          <p className="mb-1 pl-14 text-xs text-ink-muted">
            Whole night{" "}
            {zoomed
              ? `(showing ${formatEpochTime(domain[0])} to ${formatEpochTime(domain[1])})`
              : ""}
          </p>
          <OverviewBrush hypnogram={result.hypnogram} domain={domain} onDomain={setDomain} />
        </div>
        <ul
          className="mt-6 flex flex-wrap gap-x-6 gap-y-2 pl-14 text-sm"
          aria-label="Stage colours"
        >
          {STAGES.map((s, k) => (
            <li key={s} className="flex items-center gap-2">
              <span
                aria-hidden
                className="h-2.5 w-5 rounded-full"
                style={{ background: stageColor(k) }}
              />
              {s}
            </li>
          ))}
        </ul>
      </Panel>

      {lower ? (
        <>
          {result.agreement && (
            <Panel as="section" className="mt-6" aria-labelledby="agree-title">
              <PanelTitle id="agree-title">Compared with the sleep expert</PanelTitle>
              <p className="mt-2 max-w-prose text-sm text-ink-muted">
                This demo night comes with the expert&apos;s own scoring. The person was in the test
                set, so the model never saw them during training or model selection.
              </p>
              <dl className="mt-4 flex flex-wrap gap-x-10 gap-y-4">
                {[
                  ["Epochs scored the same", formatPercent(result.agreement.accuracy, 1)],
                  ["Cohen's kappa", formatNumber(result.agreement.kappa, 2)],
                  ["Macro-F1", formatNumber(result.agreement.macro_f1, 2)],
                ].map(([k, v]) => (
                  <div key={k}>
                    <dt className="text-sm text-ink-muted">{k}</dt>
                    <dd className="display num text-2xl">{v}</dd>
                  </div>
                ))}
              </dl>
            </Panel>
          )}

          <div className="mt-6 grid gap-6 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
            <Panel as="section" aria-label="EEG of the selected epoch">
              <EpochViewer
                jobId={result.job_id}
                epoch={selected}
                nEpochs={n}
                probabilities={result.probabilities[selected]}
                expertStage={result.expert_hypnogram?.[selected] ?? null}
                onSelect={select}
              />
            </Panel>
            <Panel as="section" aria-labelledby="stages-title">
              <PanelTitle id="stages-title">Time in each stage</PanelTitle>
              <div className="mt-6">
                <StageDonut stats={stats} />
              </div>
            </Panel>
          </div>

          <section className="mt-6" aria-label="Sleep statistics">
            <StatCards stats={stats} />
          </section>
        </>
      ) : (
        <Skeleton className="mt-6 h-[1100px] w-full" />
      )}

      <p className="mt-8 max-w-prose text-sm text-ink-muted">
        {result.disclaimer} The numbers above describe what the model predicted, not a clinical
        assessment. Model test accuracy is reported on the{" "}
        <a href="/model" className="text-accent underline underline-offset-4" data-no-export>
          model page
        </a>
        .
      </p>
    </div>
  );
}
