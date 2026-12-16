"""Turn raw recordings into per-night .npz files of 30 s Fpz-Cz epochs.

python scripts/prepare_data.py --source sleep-edf      # needs download_data.py first
python scripts/prepare_data.py --source synthetic      # offline fallback
"""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from somnus.constants import STAGES
from somnus.data.dataset import save_recording
from somnus.data.edf import load_sleep_edf_recording
from somnus.data.synthetic import synth_dataset

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("prepare")


def _one(pair: tuple[str, str], out_dir: str) -> tuple[str, int, list[int]]:
    rec = load_sleep_edf_recording(pair[0], pair[1])
    save_recording(rec, out_dir)
    assert rec.y is not None
    counts = np.bincount(rec.y[rec.y >= 0], minlength=5).tolist()
    return rec.record_id, rec.n_epochs, counts


def find_pairs(raw_dir: Path) -> list[tuple[str, str]]:
    manifest = raw_dir / "manifest.json"
    if manifest.exists():
        return [(m["psg"], m["hypnogram"]) for m in json.loads(manifest.read_text())]
    pairs = []
    for psg in sorted(raw_dir.rglob("SC4*-PSG.edf")):
        hyps = sorted(psg.parent.glob(psg.name[:7] + "*-Hypnogram.edf"))
        if hyps:
            pairs.append((str(psg), str(hyps[0])))
    return pairs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["sleep-edf", "synthetic"], default="sleep-edf")
    p.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--n-subjects", type=int, default=16, help="synthetic only")
    p.add_argument("--hours", type=float, default=8.0, help="synthetic only")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = args.out or ROOT / "data" / "processed" / args.source
    out.mkdir(parents=True, exist_ok=True)

    totals = np.zeros(5, dtype=np.int64)
    if args.source == "synthetic":
        for rec in synth_dataset(n_subjects=args.n_subjects, hours=args.hours, seed=0):
            save_recording(rec, out)
            assert rec.y is not None
            totals += np.bincount(rec.y[rec.y >= 0], minlength=5)
        log.info("wrote %d synthetic recordings -> %s", args.n_subjects, out)
    else:
        pairs = find_pairs(args.raw)
        if not pairs:
            raise SystemExit(f"No Sleep-EDF files under {args.raw}. Run download_data.py first.")
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for rid, n, counts in ex.map(_one, pairs, [str(out)] * len(pairs)):
                totals += np.asarray(counts)
                log.info("%s: %d epochs %s", rid, n, counts)
    dist = {s: int(c) for s, c in zip(STAGES, totals, strict=True)}
    log.info("class distribution: %s", dist)
    (out / "summary.json").write_text(json.dumps({"class_counts": dist}, indent=2))


if __name__ == "__main__":
    main()
