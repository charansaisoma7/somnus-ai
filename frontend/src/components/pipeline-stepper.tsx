import { Check, LoaderCircle, X } from "lucide-react";

import type { JobState, PipelineStep } from "@/lib/api";
import { formatPercent } from "@/lib/format";
import { cn } from "@/lib/utils";

const STEPS: { key: Exclude<PipelineStep, "complete">; label: string; detail: string }[] = [
  { key: "upload", label: "Upload", detail: "Sending the file to the analysis service" },
  {
    key: "reading",
    label: "Read the recording",
    detail: "Opening the EDF and picking the EEG channel",
  },
  {
    key: "preprocessing",
    label: "Clean the signal",
    detail: "Resampling to 100 Hz and filtering to 0.3-35 Hz",
  },
  {
    key: "inference",
    label: "Score each 30 s epoch",
    detail: "SomnusNet reads every epoch in context",
  },
  {
    key: "summarizing",
    label: "Summarise the night",
    detail: "Stage times, latencies and efficiency",
  },
];

const ORDER: PipelineStep[] = [...STEPS.map((s) => s.key), "complete"];

export function PipelineStepper({
  step,
  status,
  progress,
  message,
}: {
  step: PipelineStep;
  status: JobState | "uploading";
  progress: number;
  message?: string;
}) {
  const current = ORDER.indexOf(step);
  const failed = status === "failed";
  return (
    <div>
      <div
        role="progressbar"
        aria-label="Analysis progress"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(progress * 100)}
        className="h-1.5 overflow-hidden rounded-full bg-ink/10"
      >
        <div
          className={cn(
            "h-full rounded-full transition-[width] duration-300",
            failed ? "bg-danger" : "bg-accent",
          )}
          style={{ width: `${Math.max(2, progress * 100)}%` }}
        />
      </div>
      <p className="num mt-2 text-sm text-ink-muted" aria-live="polite">
        {failed ? "Analysis stopped" : `${message || "Working"} (${formatPercent(progress)})`}
      </p>
      <ol className="mt-6 space-y-4">
        {STEPS.map((s, i) => {
          const done = i < current || step === "complete";
          const active = i === current && !failed;
          const broken = i === current && failed;
          return (
            <li key={s.key} className="flex gap-4" aria-current={active ? "step" : undefined}>
              <span
                className={cn(
                  "num flex size-8 shrink-0 items-center justify-center rounded-full border text-sm",
                  done && "border-accent bg-accent text-accent-ink",
                  active && "border-accent text-accent",
                  broken && "border-danger text-danger",
                  !done && !active && !broken && "border-line/20 text-ink-muted",
                )}
              >
                {done ? (
                  <Check aria-hidden className="size-4" />
                ) : active ? (
                  <LoaderCircle aria-hidden className="size-4 animate-spin" />
                ) : broken ? (
                  <X aria-hidden className="size-4" />
                ) : (
                  i + 1
                )}
              </span>
              <div>
                <p className={cn("font-medium", done || active ? "text-ink" : "text-ink-muted")}>
                  {s.label}
                  <span className="sr-only">
                    {done ? " (done)" : active ? " (in progress)" : broken ? " (failed)" : ""}
                  </span>
                </p>
                <p className="text-sm text-ink-muted">{s.detail}</p>
              </div>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
