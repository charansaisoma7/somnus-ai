"""Build the bundled demo night from a *held-out test subject* of Sleep-EDF.

Writes backend/app/demo/demo_night.edf (single channel Fpz-Cz, unfiltered,
cropped to the scored night with 30 min wake margins) and demo_night.json
(expert hypnogram aligned 1:1 with the EDF's 30 s epochs, plus provenance).

    python scripts/make_demo_night.py --record SC4071E0

Sleep-EDF is redistributed under ODC-BY 1.0 with attribution (see JSON).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mne
import numpy as np

from somnus.data.dataset import load_recording
from somnus.data.edf import pick_channel, read_raw

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--record", default=None, help="record id; default: first test-split night")
    p.add_argument("--out", type=Path, default=ROOT / "backend" / "app" / "demo")
    args = p.parse_args()

    split = json.loads((ROOT / "reports" / "split.json").read_text())
    record = args.record
    if record is None:
        record = sorted(
            f.stem
            for f in (ROOT / "data" / "processed" / "sleep-edf").glob("*.npz")
            if f.stem[3:5] in split["test"]
        )[0]
    if record[3:5] not in split["test"]:
        raise SystemExit(f"{record} is not a test-split subject (would leak training data)")

    rec = load_recording(ROOT / "data" / "processed" / "sleep-edf" / f"{record}.npz")
    raw = read_raw(ROOT / "data" / "raw" / "sleep-cassette" / str(rec.meta["psg"]))
    ch = pick_channel(raw)
    raw.pick([ch]).load_data()
    t0 = int(rec.meta["epoch_offset"]) * 30.0
    raw.crop(tmin=t0, tmax=t0 + rec.n_epochs * 30.0, include_tmax=False)
    raw.set_annotations(None)
    raw.set_meas_date(None)
    raw.anonymize()

    args.out.mkdir(parents=True, exist_ok=True)
    edf = args.out / "demo_night.edf"
    mne.export.export_raw(str(edf), raw, fmt="edf", overwrite=True, physical_range="auto")
    assert rec.y is not None
    meta = {
        "display_name": f"Sleep-EDF {record} (held-out subject {record[3:5]}).edf",
        "record_id": record,
        "subject_id": record[3:5],
        "channel": ch,
        "n_epochs": rec.n_epochs,
        "expert_hypnogram": rec.y.astype(int).tolist(),
        "stage_counts": np.bincount(rec.y[rec.y >= 0], minlength=5).tolist(),
        "source": "Sleep-EDF Database Expanded (sleep-cassette), PhysioNet",
        "license": "Open Data Commons Attribution License v1.0",
        "citation": "Kemp et al., IEEE-BME 47(9):1185-1194 (2000); Goldberger et al., "
        "Circulation 101(23):e215-e220 (2000)",
        "note": "Subject held out from training and model selection (test split).",
    }
    (args.out / "demo_night.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {edf} ({edf.stat().st_size / 1e6:.1f} MB), {rec.n_epochs} epochs")


if __name__ == "__main__":
    main()
