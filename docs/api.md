# API reference

Base URL `http://localhost:8000`. Interactive docs: `/docs` (Swagger UI),
`/redoc`, schema at `/openapi.json`.

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/api/analyze` | Upload an `.edf` (multipart field `file`) -> `202` + job id |
| `POST` | `/api/demo/jobs` | Run the full pipeline on the bundled demo night (live progress) |
| `GET` | `/api/jobs/{id}` | Status: `queued / running / done / failed`, `step`, `progress` 0-1 |
| `GET` | `/api/jobs/{id}/events` | Same as Server-Sent Events (`text/event-stream`), ends on done/failed |
| `WS` | `/api/jobs/{id}/ws` | Same over WebSocket (one JSON message per update) |
| `GET` | `/api/results/{id}` | Full analysis (see below); `409` while running or if failed |
| `GET` | `/api/results/{id}/epochs/{i}?sfreq=100` | Filtered EEG of epoch `i` in uV (10-100 Hz output) |
| `GET` | `/api/demo` | Cached analysis of the demo night, incl. expert hypnogram + agreement |
| `GET` | `/api/model` | Model metadata, test metrics, confusion matrix, ablation, baselines |
| `GET` | `/api/health` | `ok` / `degraded` (model missing), model version, queue backend |

## Pipeline steps

`upload -> reading -> preprocessing -> inference -> summarizing -> complete`

## Result schema (abridged)

```jsonc
{
  "job_id": "3f2c...",
  "disclaimer": "Educational project. Not a medical device. ...",
  "epoch_sec": 30,
  "stages": ["Wake", "N1", "N2", "N3", "REM"],
  "model": { "name": "SomnusNet", "version": "0.1.0", "seq_len": 15, "test_macro_f1": 0.0, "test_kappa": 0.0 },
  "recording": { "filename": "night.edf", "channel": "EEG Fpz-Cz", "original_sfreq": 100, "n_epochs": 976, "duration_min": 488 },
  "hypnogram": [0, 0, 1, 2, ...],                 // stage index per epoch
  "probabilities": [[0.91, 0.06, 0.02, 0.0, 0.01], ...],
  "confidence": [0.91, ...],                     // max probability per epoch
  "stats": {
    "time_in_bed_min": 488, "total_sleep_time_min": 0, "sleep_period_time_min": 0,
    "sleep_efficiency_pct": 0, "sleep_onset_latency_min": 0, "n2_latency_min": 0,
    "rem_latency_min": 0, "waso_min": 0, "awakenings": 0, "stage_transitions": 0,
    "stages": { "N2": { "minutes": 0, "percent_of_tst": 0, "epochs": 0 }, ... },
    "mean_confidence": 0, "low_confidence_epochs": 0
  },
  "eeg_overview": { "points_per_epoch": 10, "min": [...], "max": [...] },
  "expert_hypnogram": null,                     // demo night only
  "agreement": null                             // demo night only: accuracy, macro_f1, kappa
}
```

Statistic definitions: time in bed = whole recording; sleep onset = first
non-wake epoch; N2 latency from recording start; REM latency from sleep onset;
WASO = wake between sleep onset and final awakening; efficiency = TST / time in bed.

## Errors

| Code | When |
| --- | --- |
| `404` | Unknown / expired job or epoch out of range |
| `409` | Result requested while the job is queued, running or failed |
| `413` | Upload larger than `SOMNUS_MAX_UPLOAD_MB` (default 300) |
| `415` | Not an `.edf` file, or the first 8 bytes are not an EDF header |
| `429` | Rate limit (default 10 analyses / min / IP, 240 other requests / min / IP); `Retry-After` header set |
| `503` | Model not loaded (health is `degraded`) |

A job whose file passes the header check but cannot be parsed, has no EEG
channel, is shorter than 30 s or longer than 48 h ends in `failed` with a
human-readable `error`.

## Privacy

Uploads are written to a per-job temp directory, **deleted as soon as the
analysis finishes**, and derived data (epochs + result) are purged after
`SOMNUS_JOB_TTL_MINUTES` (default 60).

## Configuration

All settings are environment variables prefixed with `SOMNUS_`; see
[`.env.example`](../.env.example). `SOMNUS_QUEUE_BACKEND=redis` moves analyses
to `python -m app.worker` processes (used by docker-compose).
