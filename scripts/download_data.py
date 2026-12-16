"""Download Sleep-EDF Expanded (sleep-cassette) recordings.

Parallel, resumable, SHA-1 verified. Requires network access.

    python scripts/download_data.py --n-subjects 20          # first 20 subjects, both nights
    python scripts/download_data.py --all                    # all 78 subjects (~7.5 GB)
    python scripts/download_data.py --subjects 0 1 2 --nights 1
    python scripts/download_data.py --mirror physionet       # use physionet.org directly

By default files come from PhysioNet's AWS Open Data mirror, which is usually
much faster than physionet.org. Checksums come from MNE's Sleep-EDF registry.

Dataset: Kemp et al. (2000); Goldberger et al. (2000). PhysioNet,
https://physionet.org/content/sleep-edfx/1.0.0/ - Open Data Commons Attribution v1.0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIRRORS = {
    "s3": "https://physionet-open.s3.amazonaws.com/sleep-edfx/1.0.0/sleep-cassette/",
    "physionet": "https://physionet.org/files/sleep-edfx/1.0.0/sleep-cassette/",
}
# Subjects 0..82; a few IDs are absent from the cassette study.
ALL_SUBJECTS = [s for s in range(83) if s not in (39, 68, 69, 78, 79)]
log = logging.getLogger("download")


def load_registry() -> dict[str, str]:
    """filename -> sha1, from the checksum file shipped with MNE."""
    import mne.datasets.sleep_physionet as sp

    sums = Path(sp.__file__).parent / "SHA1SUMS"
    reg = {}
    for line in sums.read_text().splitlines():
        if line.strip():
            sha, name = line.split()
            reg[name] = sha
    return reg


def sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, expected_sha1: str, retries: int = 6) -> Path:
    if dest.exists() and sha1(dest) == expected_sha1:
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            start = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-"} if start else {})
            with urllib.request.urlopen(req, timeout=60) as resp:
                mode = "ab" if start and resp.status == 206 else "wb"
                with part.open(mode) as f:
                    while chunk := resp.read(1 << 16):
                        f.write(chunk)
            if sha1(part) != expected_sha1:
                part.unlink()
                raise OSError("checksum mismatch")
            part.replace(dest)
            return dest
        except Exception as exc:
            log.warning("%s attempt %d/%d failed: %s", dest.name, attempt, retries, exc)
            time.sleep(min(30, 2**attempt))
    raise RuntimeError(f"failed to download {url}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--n-subjects", type=int, default=20)
    g.add_argument("--subjects", type=int, nargs="+")
    g.add_argument("--all", action="store_true")
    p.add_argument("--nights", type=int, nargs="+", default=[1, 2])
    p.add_argument("--mirror", choices=sorted(MIRRORS), default="s3")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--out", type=Path, default=ROOT / "data" / "raw" / "sleep-cassette")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.all:
        subjects = ALL_SUBJECTS
    elif args.subjects:
        subjects = args.subjects
    else:
        subjects = ALL_SUBJECTS[: args.n_subjects]

    registry = load_registry()
    jobs: list[tuple[str, str]] = []  # (psg, hypnogram) file names
    for s in subjects:
        for n in args.nights:
            prefix = f"SC4{s:02d}{n}"
            psg = [f for f in registry if f.startswith(prefix) and f.endswith("-PSG.edf")]
            hyp = [f for f in registry if f.startswith(prefix) and f.endswith("-Hypnogram.edf")]
            if psg and hyp:
                jobs.append((psg[0], hyp[0]))
            else:
                log.warning("subject %d night %d not available", s, n)

    args.out.mkdir(parents=True, exist_ok=True)
    base = MIRRORS[args.mirror]
    files = [f for pair in jobs for f in pair]
    log.info("downloading %d files for %d recordings from %s", len(files), len(jobs), args.mirror)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch, base + f, args.out / f, registry[f]): f for f in files}
        for i, fut in enumerate(as_completed(futs), 1):
            fut.result()
            log.info("[%d/%d] %s", i, len(files), futs[fut])

    manifest = [{"psg": str(args.out / a), "hypnogram": str(args.out / b)} for a, b in sorted(jobs)]
    (args.out.parent / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info("done: %d recordings -> %s", len(manifest), args.out.parent / "manifest.json")


if __name__ == "__main__":
    main()
