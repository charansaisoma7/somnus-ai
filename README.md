<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
  <img alt="SomnusAI: sleep staging from a single channel of EEG. Real EEG traces of the five sleep stages draw in under the title." src="docs/assets/banner-dark.svg" width="100%">
</picture>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/typing-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/typing-light.svg">
    <img alt="Upload an overnight EEG, get the night back as a hypnogram. Held-out subjects: macro-F1 0.829, Cohen's kappa 0.842." src="docs/assets/typing-dark.svg">
  </picture>
</p>

<p align="center">
  <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-8296FA?style=flat-square&labelColor=141A3A">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-CNN%20%2B%20BiLSTM-A78BFA?style=flat-square&labelColor=141A3A">
  <img alt="ONNX Runtime" src="https://img.shields.io/badge/ONNX%20Runtime-CPU-5EC8F2?style=flat-square&labelColor=141A3A">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-REST%20%2B%20SSE-5EC8F2?style=flat-square&labelColor=141A3A">
  <img alt="Next.js 14" src="https://img.shields.io/badge/Next.js-14-E8EAF8?style=flat-square&labelColor=141A3A">
  <img alt="Test macro-F1 0.829 on held-out subjects" src="https://img.shields.io/badge/test%20macro--F1-0.829-F06BB0?style=flat-square&labelColor=141A3A">
  <img alt="License MIT" src="https://img.shields.io/badge/license-MIT-A3ACD0?style=flat-square&labelColor=141A3A">
  <img alt="Not a medical device" src="https://img.shields.io/badge/medical%20device-no-F5B544?style=flat-square&labelColor=141A3A">
  <!-- After pushing to GitHub, add the CI badge:
  <img alt="CI" src="https://github.com/OWNER/REPO/actions/workflows/ci.yml/badge.svg"> -->
</p>

> [!WARNING]
> **Educational project, not a medical device.** SomnusAI has not been
> clinically validated or cleared by any regulator. Do not use it to diagnose,
> screen for or treat any sleep disorder, or to make any decision about
> anyone's health.

SomnusAI reads an overnight EEG recording (EDF), cuts it into 30-second epochs
and scores each one as **Wake, N1, N2, N3 or REM** with a 1D-CNN + BiLSTM that
looks at 4.5 minutes of context. The web app draws the night as an animated
hypnogram you can zoom, with the EEG of any epoch, the model's confidence, and
the usual sleep statistics.

<p align="center">
  <img alt="Demo: the landing page's EEG recorder plays through the night; Try the demo night starts an analysis; the results dashboard draws the hypnogram, shows a tooltip on hover, and steps through EEG epochs with their stage probabilities." src="docs/assets/demo.gif" width="880">
</p>

## The demo night

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hypnogram-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hypnogram-light.svg">
  <img alt="Hypnogram of Sleep-EDF night SC4071E0 as SomnusNet scores it, with the expert's scoring underneath. They agree on 90.4% of epochs, kappa 0.87." src="docs/assets/hypnogram-dark.svg" width="100%">
</picture>

Sleep-EDF night SC4071E0 belongs to a test-split subject: the model never saw
it during training or model selection. Above is the shipped ONNX model's
scoring; the strip underneath is the sleep expert's. They agree on 90.4% of the
976 epochs (Cohen's κ 0.87). The figure is regenerated from the model by
`make readme-assets`.

## Results

Held-out test set: 4 subjects (8 nights, 9,155 scored epochs), split by
subject and never used for training or model selection.

| Model | Acc | Macro-F1 | Cohen's κ | F1 N1 |
| --- | --- | --- | --- | --- |
| **SomnusNet** (CNN + BiLSTM, L = 9) | 0.883 | **0.829** | 0.842 | 0.545 |
| Band power + LightGBM | 0.877 | 0.807 | 0.834 | 0.452 |
| Band power + logistic regression | 0.860 | 0.797 | 0.814 | 0.432 |

> [!NOTE]
> **Trained on a subset.** These numbers come from 20 of the 78 Sleep-EDF
> sleep-cassette subjects (13 train / 3 validation / 4 test), trained on a
> CPU. The full 78-subject run is scripted in
> [`notebooks/full_sleep_edf_colab.ipynb`](notebooks/full_sleep_edf_colab.ipynb)
> but has not been run, so no full-dataset numbers are claimed. Every number in
> this README comes from an actual run in this repository
> ([`reports/metrics.json`](reports/metrics.json)).

<details>
<summary><b>Per-class F1 and the context-length ablation</b></summary>

| Model | Wake | N1 | N2 | N3 | REM |
| --- | --- | --- | --- | --- | --- |
| SomnusNet | 0.953 | 0.545 | 0.895 | 0.851 | 0.903 |
| Band power + LightGBM | 0.941 | 0.452 | 0.893 | 0.874 | 0.875 |
| Band power + logistic regression | 0.901 | 0.432 | 0.888 | 0.899 | 0.863 |

How many neighbouring 30 s epochs the BiLSTM sees (L), chosen on **validation**
macro-F1:

| L (epochs) | Val macro-F1 | Test macro-F1 | Test κ | Test F1 N1 |
| --- | --- | --- | --- | --- |
| 1 | 0.749 | 0.788 | 0.812 | 0.373 |
| 3 | 0.782 | 0.829 | 0.844 | 0.499 |
| 5 | 0.772 | 0.834 | 0.849 | 0.522 |
| **9 (selected)** | **0.801** | 0.829 | 0.842 | 0.545 |
| 15 | 0.800 | 0.841 | 0.857 | 0.532 |

L = 15 scores higher on test, but the choice was made on validation, so L = 9
ships. N1 is the hard class for every model, as it is for human scorers.

The confusion matrix, figures and full metrics are in
[`reports/RESULTS.md`](reports/RESULTS.md) and the
[model card](docs/model_card.md).

</details>

## How it works

```mermaid
flowchart LR
  edf["EDF: Fpz-Cz<br/>100 Hz, 0.3-35 Hz"] --> epochs["30 s epochs<br/>robust z-score"]
  epochs --> cnn["1D-CNN encoder<br/>0.5 s / 1 s / 4 s kernels"]
  cnn --> lstm["BiLSTM over 9 epochs<br/>(4.5 min of context)"]
  lstm --> head["Wake / N1 / N2 / N3 / REM<br/>for every epoch"]
```

The model runs as ONNX on CPU: an 8-hour night takes 0.8 s on the
development laptop. Windows of 9 epochs slide across the night with a stride
of 4, and overlapping predictions are averaged.

```mermaid
flowchart LR
  browser(["Browser"]) -->|"pages"| web["frontend<br/>Next.js 14"]
  browser -->|"POST /api/analyze<br/>SSE /api/jobs/{id}/events"| api["api<br/>FastAPI"]
  api -->|"enqueue job"| redis[("redis<br/>queue + job status")]
  worker["worker<br/>ONNX Runtime"] -->|"pop job, write status"| redis
  api -.->|"uploads / results"| vol[("shared volume")]
  worker -.->|"read EDF, write result"| vol
```

<details>
<summary><b>One analysis, step by step</b></summary>

```mermaid
sequenceDiagram
  participant B as Browser
  participant A as API
  participant R as Redis
  participant W as Worker
  B->>A: POST /api/analyze (EDF)
  A->>A: validate size and EDF header
  A->>R: status = queued, push job
  A-->>B: 202 {job_id}
  B->>A: GET /api/jobs/{id}/events (SSE)
  W->>R: pop job
  loop read, clean, score, summarise
    W->>R: status = running, progress
    A-->>B: progress event
  end
  W->>R: status = done
  W->>W: delete the upload
  A-->>B: done event
  B->>A: GET /api/results/{id}
  A-->>B: hypnogram, probabilities, statistics
```

Without Redis (`SOMNUS_QUEUE_BACKEND=local`, the default for `make serve`) the
API runs analyses in its own thread pool, with the same endpoints.

</details>

## Quickstart

### Docker (everything)

```bash
cp .env.example .env        # optional: every value has a default
make up                     # = docker compose up --build -d
# web  http://localhost:3000
# api  http://localhost:8000/docs
python scripts/smoke_test.py   # demo night through queue, worker and model
make down
```

Four services: `frontend` (Next.js standalone server), `api` (FastAPI),
`worker` (same image as the API, `python -m app.worker`) and `redis`. Both
images are multi-stage and run as non-root users; the API image has no PyTorch,
only ONNX Runtime.

> [!NOTE]
> Docker was not available in the environment this was built in, so the
> images were not built here. Each image's layout was reproduced locally
> instead: the API from a clean virtualenv, the web app from Next's standalone
> output. The smoke test passed against both. The CI workflow builds the
> images and runs the same smoke test against `docker compose up`.

### Without Docker

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
make setup                  # ml[train,dev] + backend[redis,dev], editable
make serve                  # API on :8000, analyses in a thread pool (no Redis)

make setup-web
make web                    # Next.js dev server on :3000
```

On Windows without `make`, run the commands from the [Makefile](Makefile)
directly.

## Reproduce the model

```bash
make data                   # download 20 Sleep-EDF subjects (~1.9 GB) and preprocess
# or, offline:  make data-synthetic
make baseline               # band power + LightGBM / logistic regression
make ablation               # trains L = 1, 3, 5, 9, 15 (~1 h on 12 CPU cores)
make export                 # best checkpoint -> ml/models/somnus.onnx + TorchScript
make report                 # reports/RESULTS.md
make assets readme-assets   # refresh the web app's data and the README figures
```

Training uses fixed seeds, a subject-level split and class-weighted loss;
configs are in [`ml/configs/`](ml/configs). For all 78 subjects, open the
[Colab notebook](notebooks/full_sleep_edf_colab.ipynb) on a GPU runtime.

## Web app

- **Landing:** a chart-recorder animation of real Fpz-Cz EEG from the demo
  night that switches waveform as its cursor crosses stages, the demo
  button and EDF drag-and-drop upload.
- **Processing:** live progress over SSE, with a polling fallback.
- **Results:** a hypnogram that draws in, with a confidence strip, EEG
  amplitude envelope and the expert's lane. It has hover details,
  click and arrow-key epoch selection, and brush zoom. It is synced to a 30 s
  EEG viewer with stage probabilities. There are a stage donut, sleep
  statistics and PNG/PDF export.
- **The model:** architecture, test metrics against the baselines, the
  ablation, and an interactive confusion matrix.

Dark and light themes, keyboard accessible, `prefers-reduced-motion`
respected, usable at 360 px. Design notes are in [docs/design.md](docs/design.md).

<details>
<summary><b>Lighthouse scores</b></summary>

Lighthouse 12, mobile preset (simulated slow 4G), production build on the
development laptop:

| Page | Performance | Accessibility | Best practices | SEO |
| --- | --- | --- | --- | --- |
| Landing | 90 | 100 | 100 | 100 |
| The model | 94 | 100 | 100 | 100 |
| Confusion matrix | 94 | 100 | 100 | 100 |
| Results (demo night) | 88 | 100 | 100 | 100 |

On the desktop preset the results page scores 100 for performance; on mobile it
is held back by fetching the night's data (75 KB gzipped) after load.

</details>

## API

```bash
curl -F "file=@night.edf" localhost:8000/api/analyze      # -> 202 {"job_id": ...}
curl -N localhost:8000/api/jobs/<job_id>/events             # live progress (SSE)
curl localhost:8000/api/results/<job_id>                    # hypnogram, probabilities, stats
curl localhost:8000/api/demo                                # the bundled held-out night
curl localhost:8000/api/health
```

OpenAPI docs at `/docs`. Uploads are deleted as soon as the analysis finishes,
and results expire after 60 minutes. Rate limits, statistic definitions and
error codes are in [docs/api.md](docs/api.md).

## Development

| Command | What it does |
| --- | --- |
| `make test` | pytest (ml, api) and vitest (web) |
| `make lint` | ruff, mypy, ESLint, `tsc --noEmit` |
| `make up` / `make down` | the Docker stack |
| `make readme-assets` | regenerate the banner, hypnogram and typing SVGs |
| `make demo-gif` | record `docs/assets/demo.gif` with Playwright (stack must be running) |

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on every push
and pull request:

- **Python:** lint, types, both test suites, and the synthetic data → baseline
  pipeline on a clean machine.
- **Web:** lint, types, formatting, tests and a production build.
- **Docker:** builds the images, starts the compose stack and runs
  `scripts/smoke_test.py` against it.

```
ml/        somnus package: data, features, models, training, evaluation, export
backend/   FastAPI service and worker (ONNX Runtime, no PyTorch)
frontend/  Next.js 14 web app (TypeScript, Tailwind, D3, Framer Motion)
scripts/   download, preprocessing, demo night, assets, smoke test, demo recording
reports/   metrics.json and figures from real runs
docs/      data, API, model card, design notes, README assets
```

## Data, license and citations

Code: MIT ([LICENSE](LICENSE)). Data: Sleep-EDF Database Expanded, Open Data
Commons Attribution License v1.0. The demo night is redistributed under that
license.

- Kemp B, Zwinderman AH, Tuk B, Kamphuisen HAC, Oberyé JJL. Analysis of a
  sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the
  EEG. *IEEE Trans Biomed Eng* 47(9):1185-1194, 2000.
- Goldberger A, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*
  101(23):e215-e220, 2000.
