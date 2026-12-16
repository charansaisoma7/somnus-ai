# Data pipeline

## Source

**Sleep-EDF Database Expanded**, sleep-cassette study (SC4ssN): 78 healthy
subjects aged 25-101, two ~20 h ambulatory recordings each, scored by experts
in Rechtschaffen & Kales stages. Distributed by PhysioNet under the
Open Data Commons Attribution License v1.0.

## Steps

| Step | Where | Detail |
| --- | --- | --- |
| Download | `scripts/download_data.py` | PhysioNet AWS Open Data mirror (or physionet.org), 16 parallel resumable downloads, SHA-1 checked against MNE's registry |
| Channel | `somnus.data.edf.pick_channel` | `EEG Fpz-Cz` (aliases accepted; falls back to the first EEG channel for uploads) |
| Filter | `preprocess_signal` | resample to 100 Hz if needed; 4th-order zero-phase Butterworth band-pass 0.3-35 Hz |
| Epoch | `epoch_signal` | non-overlapping 30 s windows (3000 samples), trailing partial epoch dropped |
| Labels | `labels_from_annotations` | W->Wake, 1->N1, 2->N2, **3 and 4 -> N3**, R->REM; `?` and `Movement time` -> `-1` |
| Trim | `trim_wake` | keep 30 min of wake before sleep onset and after final sleep (Supratak et al., 2017) |
| Store | `somnus.data.dataset.save_recording` | one compressed `.npz` per night in `data/processed/sleep-edf/` |

Unscored / movement epochs (`-1`) are **kept in place** so neighbouring epochs
stay contiguous for the sequence model, but they are excluded from the loss
and from every metric.

## Splits

`split_by_subject` shuffles *subject IDs* with a fixed seed and assigns whole
subjects to train / val / test (both nights of a person always stay together).
Splitting by epoch would leak a person's EEG signature into the test set and
inflate scores. A unit test asserts the splits are disjoint.

## Synthetic fallback

`scripts/prepare_data.py --source synthetic` generates deterministic fake
nights (`somnus.data.synthetic`) with stage-typical spectra (alpha in wake,
spindles and K-complexes in N2, slow waves in N3, saw-tooth waves and eye
movements in REM), cycle-structured hypnograms, per-subject gain/frequency
jitter, and deliberately ambiguous epochs. It exists so that the full stack
runs offline and in CI. **Scores on synthetic data say nothing about
real-world performance** and are never reported as results.
