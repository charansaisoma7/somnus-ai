# Model card: SomnusNet

> **Not a medical device.** SomnusNet is an educational / portfolio model. It
> has not been clinically validated, is not cleared by any regulator, and must
> not be used to diagnose, screen for, or treat any sleep disorder or to make
> any decision about a person's health.

## Overview

| | |
| --- | --- |
| Task | 5-class sleep staging (Wake, N1, N2, N3, REM) of 30 s epochs |
| Input | Single-channel EEG, Fpz-Cz, 100 Hz, band-passed 0.3-35 Hz, per-recording robust z-score |
| Output | Per-epoch class probabilities |
| Architecture | Multi-scale 1D-CNN epoch encoder (3 branches, first kernels 0.5 s / 1 s / 4 s, BatchNorm, GELU, dropout 0.3) -> 1-layer BiLSTM (128 units/direction) over L = 9 consecutive epochs (4.5 min) -> linear head on [context, epoch embedding] |
| Parameters | 499,845 |
| Formats | ONNX (served by the API with ONNX Runtime), TorchScript |
| Code | `ml/somnus/models/seqnet.py`, training `ml/somnus/train.py`, export `ml/somnus/export.py` |

## Training data

Sleep-EDF Database Expanded, sleep-cassette study (Kemp et al., 2000;
PhysioNet), Open Data Commons Attribution License v1.0.

* **Subset used for the committed model:** the first 20 subjects (39 nights;
  subject 13 has a single night). Full-scale training on all 78 subjects is
  scripted in `notebooks/full_sleep_edf_colab.ipynb` but was not run here (CPU
  only, no GPU in the development environment).
* Subject-level split (seed 42): 13 train / 3 validation / 4 test subjects.
  Both nights of a subject always stay in the same split.
* R&K stages mapped to AASM: S3 and S4 merged into N3; unscored and movement
  epochs excluded from loss and metrics.
* Wake trimmed to 30 min before sleep onset and after final awakening.
* Class imbalance handled with inverse-frequency ("balanced") class weights
  in the cross-entropy loss, normalised to mean 1 (N1 2.06, N2 0.34).
* AdamW, one-cycle LR (max 2e-3), label smoothing 0.05, gain/noise
  augmentation; CPU training, about 40 s per epoch for L = 9.
* Export checks: ONNX vs PyTorch max abs diff 1.7e-06; ONNX Runtime CPU time for an 8 h night 776 ms.

## Evaluation

Held-out test set: 4 subjects, 8 nights, 9155 scored epochs.

| Model | Acc | Macro-F1 | Cohen's kappa | F1 Wake | F1 N1 | F1 N2 | F1 N3 | F1 REM |
|---|---|---|---|---|---|---|---|---|
| SomnusNet, L = 9 (shipped) | 0.883 | 0.829 | 0.842 | 0.953 | 0.545 | 0.895 | 0.851 | 0.903 |
| Band power + LightGBM | 0.877 | 0.807 | 0.834 | 0.941 | 0.452 | 0.893 | 0.874 | 0.875 |
| Band power + logistic regression | 0.860 | 0.797 | 0.814 | 0.901 | 0.432 | 0.888 | 0.899 | 0.863 |

Most remaining errors on the test set: N3 predicted as N2 (24 % of N3 epochs),
N1 confused with N2 and REM (12 % each), and N2 predicted as N1 or REM.
See `reports/confusion_somnusnet.png`.

Metrics are computed over all epochs of the held-out test subjects
(`reports/metrics.json`). Model selection (context length L, early-stopping
epoch) used **validation** macro-F1 only; the test set was evaluated once
per trained model.

### Context-length ablation

| L (30 s epochs of context) | Val macro-F1 | Test macro-F1 | Test kappa | Test F1 N1 | Best epoch |
|---|---|---|---|---|---|
| 1 | 0.749 | 0.788 | 0.812 | 0.373 | 12 |
| 3 | 0.782 | 0.829 | 0.844 | 0.499 | 18 |
| 5 | 0.772 | 0.834 | 0.849 | 0.522 | 18 |
| 9 (selected) | 0.801 | 0.829 | 0.842 | 0.545 | 4 |
| 15 | 0.800 | 0.841 | 0.857 | 0.532 | 14 |

Sequence context is what moves the model past the feature baseline: going from
L = 1 (a single epoch) to L = 3 adds +0.04 macro-F1 and +0.13 N1 F1. Beyond
L = 3 the differences (0.829-0.841) are within the noise of a 4-subject test
set. L = 9 was selected because it had the highest **validation** macro-F1
(0.801 vs 0.800 for L = 15); L = 15 scores slightly higher on test, but
choosing it for that reason would leak the test set into model selection.

Each L was trained once with seed 42 for up to 20 epochs (early stopping on
validation macro-F1, patience 6, no stop before epoch 15). An earlier run
without the minimum-epoch rule stopped L = 9 and L = 15 at epoch 10 while
the learning rate was still high and gave L = 15 a test macro-F1 of 0.783;
that run was discarded and is not reported above. No seed repeats were run,
so there are no confidence intervals.

## Intended use

* Learning / demonstrating ML engineering for physiological time series.
* Exploring the shape of one's own *research* EEG recordings in the SomnusAI demo UI.

## Out-of-scope use

* Any clinical, diagnostic or screening purpose (sleep apnea, narcolepsy,
  insomnia, etc.).
* Consumer sleep tracking claims or health advice.
* Paediatric data, patients on medication, or populations not represented
  in Sleep-EDF.

## Limitations and known failure modes

* **Small training set.** 13 training subjects, all from one study, one
  recording system (Sleep-EDF cassette recorder), one montage. Expect worse
  performance on other devices, electrode placements, sampling rates, or
  noisy home recordings.
* **N1 is unreliable.** N1 F1 is far below the other stages, as for human
  scorers (inter-rater agreement on N1 is typically only ~0.2-0.6 kappa).
* **Single-channel.** No EOG / EMG, so REM vs. N1 and Wake vs. N1 rely on
  EEG features alone.
* **Population.** Sleep-EDF cassette subjects are healthy adults aged
  25-101 recorded in 1989-1994; no sleep-disorder patients.
* **Normalisation.** Inputs are standardised per recording; very short
  recordings (< ~1 h) or recordings dominated by artefact will be
  normalised poorly.
* **Confidence is not calibration.** The probabilities shown in the UI are
  softmax outputs averaged over overlapping windows; they were not
  calibrated and should not be read as the probability that a stage is
  correct.
* **Labels.** Expert R&K scoring from the 1990s, converted to AASM; this is
  not identical to modern AASM scoring.

## Ethical considerations

EEG is sensitive health data. The demo API processes uploads in memory /
temporary storage only and deletes them after analysis; do not upload
recordings you are not authorised to share. Automated staging may
encode biases of the training population (age, recording hardware).

## Citation

* Kemp B, Zwinderman AH, Tuk B, Kamphuisen HAC, Oberye JJL. Analysis of a
  sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of
  the EEG. IEEE-BME 47(9):1185-1194 (2000).
* Goldberger A, et al. PhysioBank, PhysioToolkit, and PhysioNet: Components
  of a new research resource for complex physiologic signals. Circulation
  101(23):e215-e220 (2000).
* Supratak A, Dong H, Wu C, Guo Y. DeepSleepNet: a model for automatic sleep
  stage scoring based on raw single-channel EEG. IEEE TNSRE 25(11) (2017) -
  inspiration for the multi-scale encoder and preprocessing protocol.
