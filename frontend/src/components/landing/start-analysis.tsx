"use client";

import { FileUp, LoaderCircle, MoonStar } from "lucide-react";
import { useRouter } from "next/navigation";
import { useCallback, useId, useRef, useState } from "react";

import { PipelineStepper } from "@/components/pipeline-stepper";
import { Button } from "@/components/ui/button";
import { Panel } from "@/components/ui/panel";
import { ApiError, MAX_UPLOAD_MB, startDemoJob, uploadEdf, validateEdf } from "@/lib/api";
import { formatBytes } from "@/lib/format";
import { cn } from "@/lib/utils";

type State =
  | { kind: "idle" }
  | { kind: "starting-demo" }
  | { kind: "uploading"; file: File; progress: number; abort: () => void };

export function DemoButton({ className }: { className?: string }) {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const start = async () => {
    setBusy(true);
    setError(null);
    try {
      const job = await startDemoJob();
      router.push(`/analyze/${job.job_id}`);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "The demo could not be started.");
      setBusy(false);
    }
  };
  return (
    <div className={className}>
      <Button size="lg" onClick={start} disabled={busy}>
        {busy ? <LoaderCircle aria-hidden className="animate-spin" /> : <MoonStar aria-hidden />}
        {busy ? "Starting the demo" : "Try the demo night"}
      </Button>
      {error && (
        <p role="alert" className="mt-3 max-w-prose text-sm text-danger">
          {error}
        </p>
      )}
    </div>
  );
}

export function UploadPanel() {
  const router = useRouter();
  const inputId = useId();
  const inputRef = useRef<HTMLInputElement>(null);
  const [state, setState] = useState<State>({ kind: "idle" });
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const start = useCallback(
    (file: File) => {
      setNotice(null);
      const problem = validateEdf(file);
      if (problem) {
        setError(problem);
        return;
      }
      setError(null);
      const { promise, abort } = uploadEdf(file, (progress) =>
        setState((s) => (s.kind === "uploading" ? { ...s, progress } : s)),
      );
      setState({ kind: "uploading", file, progress: 0, abort });
      promise
        .then((job) => router.push(`/analyze/${job.job_id}`))
        .catch((e: unknown) => {
          setState({ kind: "idle" });
          if (e instanceof DOMException && e.name === "AbortError") {
            setNotice(`Upload of ${file.name} cancelled.`);
            return;
          }
          setError(e instanceof ApiError ? e.message : "The upload failed. Try again.");
        });
    },
    [router],
  );

  if (state.kind === "uploading") {
    return (
      <Panel as="section" aria-labelledby={`${inputId}-title`}>
        <h2 id={`${inputId}-title`} className="font-semibold">
          Uploading {state.file.name}
        </h2>
        <p className="num text-sm text-ink-muted">{formatBytes(state.file.size)}</p>
        <div className="mt-6">
          <PipelineStepper
            step="upload"
            status="uploading"
            progress={state.progress * 0.05}
            message="Uploading"
          />
        </div>
        <Button variant="secondary" className="mt-6" onClick={state.abort}>
          Cancel upload
        </Button>
      </Panel>
    );
  }

  return (
    <Panel as="section" aria-labelledby={`${inputId}-title`} className="flex flex-col">
      <h2 id={`${inputId}-title`} className="font-semibold">
        Analyse your own recording
      </h2>
      <p className="mt-1 text-sm text-ink-muted">
        An overnight EDF file with an Fpz-Cz (or other frontal) EEG channel, up to {MAX_UPLOAD_MB}{" "}
        MB. The file is deleted as soon as the analysis finishes.
      </p>
      <label
        htmlFor={inputId}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          const file = e.dataTransfer.files[0];
          if (file) start(file);
        }}
        className={cn(
          "mt-4 flex min-h-40 flex-1 cursor-pointer flex-col items-center justify-center gap-2 rounded-control border-2 border-dashed p-6 text-center transition-colors",
          // tailwind-merge drops a bare `outline` next to `outline-2`, so set the style explicitly.
          "focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-accent focus-within:[outline-style:solid]",
          dragging ? "border-accent bg-accent/10" : "border-line/25 hover:border-line/50",
        )}
      >
        <FileUp aria-hidden className="size-6 text-ink-muted" />
        <span className="font-medium">Drop an .edf file here, or choose one</span>
        <span className="text-sm text-ink-muted">Analysis takes a few seconds per night</span>
        <input
          ref={inputRef}
          id={inputId}
          type="file"
          accept=".edf,.EDF"
          className="sr-only"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) start(file);
            e.target.value = "";
          }}
        />
      </label>
      {error && (
        <p role="alert" className="mt-3 text-sm text-danger">
          {error}
        </p>
      )}
      {notice && !error && (
        <p role="status" className="mt-3 text-sm text-ink-muted">
          {notice}
        </p>
      )}
    </Panel>
  );
}
