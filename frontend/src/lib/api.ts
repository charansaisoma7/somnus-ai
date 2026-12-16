/** Typed client for the SomnusAI API (see docs/api.md). */

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(
  /\/$/,
  "",
);
export const MAX_UPLOAD_MB = Number(process.env.NEXT_PUBLIC_MAX_UPLOAD_MB ?? 300);

export type JobState = "queued" | "running" | "done" | "failed";
export type PipelineStep =
  "upload" | "reading" | "preprocessing" | "inference" | "summarizing" | "complete";

export interface JobCreated {
  job_id: string;
  status: JobState;
}

export interface JobStatus {
  job_id: string;
  status: JobState;
  step: PipelineStep;
  progress: number;
  message: string;
  error: string | null;
  filename: string | null;
}

export interface StageStat {
  minutes: number;
  percent_of_tst: number | null;
  epochs: number;
}

export interface SleepStats {
  analysis_start_epoch: number;
  analysis_end_epoch: number;
  auto_trimmed: boolean;
  time_in_bed_min: number;
  total_sleep_time_min: number;
  sleep_period_time_min: number;
  sleep_efficiency_pct: number;
  sleep_onset_latency_min: number | null;
  n2_latency_min: number | null;
  rem_latency_min: number | null;
  waso_min: number;
  awakenings: number;
  stage_transitions: number;
  stages: Record<string, StageStat>;
  mean_confidence: number;
  low_confidence_epochs: number;
}

export interface AnalysisResult {
  job_id: string;
  created_at: string;
  disclaimer: string;
  epoch_sec: number;
  stages: string[];
  model: {
    name: string;
    version: string;
    seq_len: number;
    test_macro_f1: number | null;
    test_kappa: number | null;
  };
  recording: {
    filename: string;
    channel: string;
    original_sfreq: number;
    n_epochs: number;
    duration_min: number;
  };
  hypnogram: number[];
  probabilities: number[][];
  confidence: number[];
  stats: SleepStats;
  eeg_overview: { points_per_epoch: number; min: number[]; max: number[] };
  expert_hypnogram: number[] | null;
  agreement: { accuracy: number; macro_f1: number; kappa: number; n_epochs: number } | null;
}

export interface EpochSignal {
  index: number;
  start_sec: number;
  sfreq: number;
  unit: string;
  samples: number[];
  stage: string;
  probabilities: number[];
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

const NETWORK_MESSAGE = `The analysis service is not reachable at ${API_URL}. Start it with "make serve" and try again.`;

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, { cache: "no-store", ...init });
  } catch {
    throw new ApiError(NETWORK_MESSAGE, 0);
  }
  if (!res.ok) throw new ApiError(await errorDetail(res), res.status);
  return (await res.json()) as T;
}

async function errorDetail(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as { detail?: unknown };
    if (typeof body.detail === "string") return body.detail;
  } catch {
    /* not JSON */
  }
  return `Request failed with status ${res.status}.`;
}

export const getJob = (id: string) => request<JobStatus>(`/api/jobs/${encodeURIComponent(id)}`);
export const resultUrl = (id: string) => `${API_URL}/api/results/${encodeURIComponent(id)}`;
// A finished result never changes, so it may come from the HTTP cache (and from
// the <link rel="preload"> the results page emits).
export const getResult = (id: string) =>
  request<AnalysisResult>(`/api/results/${encodeURIComponent(id)}`, { cache: "default" });
export const startDemoJob = () => request<JobCreated>("/api/demo/jobs", { method: "POST" });
export const getEpoch = (id: string, index: number, sfreq = 100, signal?: AbortSignal) =>
  request<EpochSignal>(`/api/results/${encodeURIComponent(id)}/epochs/${index}?sfreq=${sfreq}`, {
    signal,
  });

/** Client-side checks that mirror the API's, so users hear about problems early. */
export function validateEdf(file: File): string | null {
  if (!file.name.toLowerCase().endsWith(".edf")) {
    return `"${file.name}" is not an EDF file. Choose a file ending in .edf.`;
  }
  if (file.size === 0) return `"${file.name}" is empty.`;
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
    return `"${file.name}" is larger than the ${MAX_UPLOAD_MB} MB limit.`;
  }
  return null;
}

/** Upload with progress (fetch cannot report upload progress, XHR can). */
export function uploadEdf(
  file: File,
  onProgress: (fraction: number) => void,
): { promise: Promise<JobCreated>; abort: () => void } {
  const xhr = new XMLHttpRequest();
  const promise = new Promise<JobCreated>((resolve, reject) => {
    xhr.open("POST", `${API_URL}/api/analyze`);
    xhr.responseType = "json";
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) onProgress(e.loaded / e.total);
    };
    xhr.onload = () => {
      const body = xhr.response as { detail?: string } | JobCreated | null;
      if (xhr.status >= 200 && xhr.status < 300 && body) resolve(body as JobCreated);
      else {
        const detail = body && "detail" in body && body.detail;
        reject(new ApiError(detail || `Upload failed with status ${xhr.status}.`, xhr.status));
      }
    };
    xhr.onerror = () => reject(new ApiError(NETWORK_MESSAGE, 0));
    // Cancelling is the user's choice, not a failure: callers check for AbortError.
    xhr.onabort = () => reject(new DOMException("Upload cancelled.", "AbortError"));
    const form = new FormData();
    form.append("file", file);
    xhr.send(form);
  });
  return { promise, abort: () => xhr.abort() };
}

/**
 * Follow a job's progress with Server-Sent Events, falling back to polling if
 * the stream is unavailable. Returns an unsubscribe function.
 */
export function watchJob(
  id: string,
  onUpdate: (s: JobStatus) => void,
  onError: (e: ApiError) => void,
): () => void {
  let closed = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let source: EventSource | undefined;

  const finish = (s: JobStatus) => s.status === "done" || s.status === "failed";

  const poll = async () => {
    if (closed) return;
    try {
      const s = await getJob(id);
      if (closed) return;
      onUpdate(s);
      if (!finish(s)) timer = setTimeout(poll, 1000);
    } catch (e) {
      if (!closed) onError(e instanceof ApiError ? e : new ApiError(String(e), 0));
    }
  };

  if (typeof EventSource === "undefined") {
    void poll();
  } else {
    source = new EventSource(`${API_URL}/api/jobs/${encodeURIComponent(id)}/events`);
    source.onmessage = (ev) => {
      const s = JSON.parse(ev.data as string) as JobStatus;
      onUpdate(s);
      if (finish(s)) source?.close();
    };
    source.onerror = () => {
      // Stream dropped (or never opened): switch to polling, which also
      // reports 404s for unknown jobs.
      source?.close();
      source = undefined;
      if (!closed) void poll();
    };
  }

  return () => {
    closed = true;
    source?.close();
    if (timer) clearTimeout(timer);
  };
}
