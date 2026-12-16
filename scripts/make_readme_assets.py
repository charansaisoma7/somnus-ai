# ruff: noqa: E501  (long lines are SVG / CSS template text)
"""Generate the animated SVGs used by the README (dark and light variants).

* ``docs/assets/banner-{dark,light}.svg``: night-sky banner; a real 30 s Fpz-Cz
  trace of each stage from the demo night draws itself in.
* ``docs/assets/hypnogram-{dark,light}.svg``: the demo night (held-out subject)
  as SomnusNet scores it, revealed left to right, with the expert's scoring
  underneath. Predictions come from running ``ml/models/somnus.onnx`` here.
* ``docs/assets/typing-{dark,light}.svg``: a typed line that cycles through
  facts about the project; the numbers are read from ``reports/metrics.json``
  and ``ml/models/model.json``.

All motion is CSS inside the SVG and stops under ``prefers-reduced-motion``.

    python scripts/make_readme_assets.py
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from somnus.constants import STAGES
from somnus.data.edf import load_edf_epochs
from somnus.eval.metrics import evaluate
from somnus.inference import normalize_recording, predict_night

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets"
DEMO = ROOT / "backend" / "app" / "demo"

SERIF = "'Iowan Old Style','Palatino Linotype',Palatino,Georgia,serif"
SANS = "Inter,'Segoe UI',system-ui,-apple-system,'Helvetica Neue',Arial,sans-serif"
# Display order top to bottom, as in the web app: Wake, REM, N1, N2, N3.
ROW = {"Wake": 0, "REM": 1, "N1": 2, "N2": 3, "N3": 4}


@dataclass(frozen=True)
class Theme:
    name: str
    bg: str
    bg2: str
    ink: str
    muted: str
    grid: str
    accent: str
    stage: dict[str, str]


# Same tokens as frontend/src/app/globals.css (see docs/design.md).
DARK = Theme(
    "dark",
    bg="#0A1030",
    bg2="#151D52",
    ink="#E8EAF8",
    muted="#A3ACD0",
    grid="rgba(170,180,255,0.16)",
    accent="#8A8FF7",
    stage={"Wake": "#F5B544", "N1": "#5EC8F2", "N2": "#8296FA", "N3": "#A78BFA", "REM": "#F06BB0"},
)
LIGHT = Theme(
    "light",
    bg="#EEF0FA",
    bg2="#FAFBFE",
    ink="#141A3A",
    muted="#4A5280",
    grid="rgba(20,26,58,0.12)",
    accent="#4C52D9",
    stage={"Wake": "#B07400", "N1": "#0A7FB0", "N2": "#4C6AE0", "N3": "#4B2A9A", "REM": "#C02C7A"},
)

REDUCED = "@media (prefers-reduced-motion: reduce) { * { animation: none !important; } }"


def svg(w: int, h: int, label: str, body: str, style: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" aria-label="{escape(label)}">\n'
        f"<title>{escape(label)}</title>\n<style>\n{style}\n{REDUCED}\n</style>\n{body}\n</svg>\n"
    )


def polyline(xs: np.ndarray, ys: np.ndarray) -> str:
    return "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in zip(xs, ys, strict=True))


# --- banner -------------------------------------------------------------------------
def banner(t: Theme, examples: list[dict], sfreq: int) -> str:
    w, h = 1280, 340
    rng = random.Random(7)
    stars = []
    for i in range(70):
        x, y = rng.uniform(0, w), rng.uniform(0, h * 0.62)
        r = rng.choice([0.6, 0.8, 1.0, 1.3])
        o = rng.uniform(0.25, 0.8)
        cls = f' class="tw" style="animation-delay:{rng.uniform(0, 6):.1f}s"' if i % 6 == 0 else ""
        stars.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r}" opacity="{o:.2f}"{cls}/>')
    star_fill = t.ink if t.name == "dark" else t.muted

    # Five stages side by side; 6 s of each real epoch so the waveforms stay legible.
    x0, x1, base, amp = 64, w - 64, 268, 30
    gap = 24
    seg_w = (x1 - x0 - gap * 4) / 5
    n = 6 * sfreq
    traces = []
    for i, ex in enumerate(examples):
        s = np.asarray(ex["samples"], dtype=float)
        mid = len(s) // 2
        s = s[mid - n // 2 : mid + n // 2]
        s = s - np.median(s)
        s = s / (np.percentile(np.abs(s), 99) + 1e-9)
        s = np.clip(s, -1.3, 1.3)
        left = x0 + i * (seg_w + gap)
        xs = left + np.linspace(0, seg_w, len(s))
        ys = base - s * amp * (1.25 if ex["stage"] == "N3" else 1.0)
        color = t.stage[ex["stage"]]
        delay = 0.5 + i * 0.45
        traces.append(
            f'<text x="{left:.0f}" y="{base - 48}" class="lbl" fill="{color}">{ex["stage"]}</text>'
            f'<path d="{polyline(xs, ys)}" pathLength="1" class="tr" stroke="{color}" '
            f'style="animation-delay:{delay:.2f}s"/>'
        )
    body = f"""
<defs>
  <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="{t.bg2}"/><stop offset="1" stop-color="{t.bg}"/>
  </linearGradient>
  <radialGradient id="glow" cx="0.82" cy="0" r="0.6">
    <stop offset="0" stop-color="{t.accent}" stop-opacity="0.28"/>
    <stop offset="1" stop-color="{t.accent}" stop-opacity="0"/>
  </radialGradient>
</defs>
<rect width="{w}" height="{h}" rx="18" fill="url(#sky)"/>
<rect width="{w}" height="{h}" rx="18" fill="url(#glow)"/>
<g fill="{star_fill}">{"".join(stars)}</g>
<text x="64" y="104" class="title">SomnusAI</text>
<text x="66" y="146" class="sub">Sleep staging from a single channel of EEG</text>
<text x="66" y="180" class="note">Educational project. Not a medical device.</text>
<g fill="none" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round">{"".join(traces)}</g>
"""
    style = f"""
.title {{ font: 600 72px {SERIF}; fill: {t.ink}; letter-spacing: -0.5px; }}
.sub {{ font: 400 24px {SANS}; fill: {t.ink}; }}
.note {{ font: 400 17px {SANS}; fill: {t.muted}; }}
.lbl {{ font: 600 16px {SANS}; }}
.tr {{ stroke-dasharray: 1; stroke-dashoffset: 0; animation: draw 1.6s ease-out both; }}
.tw {{ animation: twinkle 4.5s ease-in-out infinite; }}
@keyframes draw {{ from {{ stroke-dashoffset: 1; }} to {{ stroke-dashoffset: 0; }} }}
@keyframes twinkle {{ 0%, 100% {{ opacity: 0.85; }} 50% {{ opacity: 0.15; }} }}
"""
    return svg(w, h, "SomnusAI: sleep staging from a single channel of EEG", body, style)


# --- hypnogram ------------------------------------------------------------------------
def runs(y: np.ndarray) -> list[tuple[int, int, int]]:
    out, i = [], 0
    while i < len(y):
        j = i
        while j < len(y) and y[j] == y[i]:
            j += 1
        out.append((int(y[i]), i, j))
        i = j
    return out


def hypnogram(t: Theme, pred: np.ndarray, expert: np.ndarray, caption: str) -> str:
    w, h = 1280, 362
    left, right, top = 92, w - 40, 40
    row_h = 46
    plot_w = right - left
    n = len(pred)

    def x(i: float) -> float:
        return left + plot_w * i / n

    def yrow(k: int) -> float:
        return top + ROW[STAGES[k]] * row_h

    grid, labels = [], []
    for name, r in ROW.items():
        yy = top + r * row_h
        grid.append(f'<line x1="{left}" x2="{right}" y1="{yy}" y2="{yy}"/>')
        labels.append(
            f'<text x="{left - 14}" y="{yy + 5}" text-anchor="end" fill="{t.stage[name]}">{name}</text>'
        )
    axis_y = top + 4 * row_h + 34
    hours = n * 30 / 3600
    for hr in range(0, int(hours) + 1):
        xx = x(hr * 120)
        labels.append(
            f'<text x="{xx:.1f}" y="{axis_y}" text-anchor="middle" class="tick">{hr}:00</text>'
        )

    # Model: thin connecting step line, then a coloured bar for each run.
    pts = []
    for k, a, b in runs(pred):
        pts += [(x(a), yrow(k)), (x(b), yrow(k))]
    step = "M" + " L".join(f"{px:.1f} {py:.1f}" for px, py in pts)
    bars = "".join(
        f'<line x1="{x(a):.1f}" x2="{x(b):.1f}" y1="{yrow(k)}" y2="{yrow(k)}" '
        f'stroke="{t.stage[STAGES[k]]}"/>'
        for k, a, b in runs(pred)
    )
    strip_y = axis_y + 26
    strip = "".join(
        f'<rect x="{x(a):.2f}" y="{strip_y}" width="{x(b) - x(a) + 0.4:.2f}" height="16" '
        f'fill="{t.stage[STAGES[k]]}"/>'
        for k, a, b in runs(expert)
    )
    legend = []
    lx = left
    for name in STAGES:
        legend.append(
            f'<rect x="{lx}" y="{h - 34}" width="14" height="14" rx="4" fill="{t.stage[name]}"/>'
            f'<text x="{lx + 21}" y="{h - 22}" class="leg">{name}</text>'
        )
        lx += 96
    body = f"""
<rect width="{w}" height="{h}" rx="18" fill="{t.bg}"/>
<defs><clipPath id="reveal"><rect class="wipe" x="{left - 8}" y="0" width="{plot_w + 16}" height="{h}"/></clipPath></defs>
<g stroke="{t.grid}" stroke-width="1">{"".join(grid)}</g>
<g class="axis">{"".join(labels)}</g>
<text x="{left - 14}" y="{strip_y + 13}" text-anchor="end" class="tick">Expert</text>
<g clip-path="url(#reveal)">
  <path d="{step}" fill="none" stroke="{t.muted}" stroke-opacity="0.55" stroke-width="1"/>
  <g stroke-width="7" stroke-linecap="round">{bars}</g>
  <g>{strip}</g>
</g>
<line class="cursor" x1="{left}" x2="{left}" y1="{top - 16}" y2="{strip_y + 22}" stroke="{t.accent}" stroke-width="2"/>
<g>{"".join(legend)}</g>
<text x="{right}" y="{h - 22}" text-anchor="end" class="cap">{escape(caption)}</text>
"""
    style = f"""
.axis text {{ font: 600 17px {SANS}; }}
.tick {{ font: 400 16px {SANS}; fill: {t.muted}; }}
.leg {{ font: 400 16px {SANS}; fill: {t.ink}; }}
.cap {{ font: 400 16px {SANS}; fill: {t.muted}; }}
.wipe {{ transform-box: fill-box; transform-origin: left; animation: wipe 3.6s cubic-bezier(.45,.05,.35,1) both; }}
.cursor {{ opacity: 0; animation: cursor 3.6s cubic-bezier(.45,.05,.35,1) both; }}
@keyframes wipe {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
@keyframes cursor {{
  0% {{ opacity: 1; transform: translateX(0); }}
  92% {{ opacity: 1; }}
  100% {{ opacity: 0; transform: translateX({plot_w}px); }}
}}
"""
    return svg(
        w, h, "Hypnogram of the demo night: SomnusNet's scoring above the expert's", body, style
    )


# --- typing line ----------------------------------------------------------------------
def typing(t: Theme, lines: list[str]) -> str:
    w, h, size = 900, 56, 22
    slot = 100 / len(lines)
    cycle = 4.2 * len(lines)
    css, body = [], []
    for i, text in enumerate(lines):
        # Fixed rendered width (textLength), so the caret can follow the reveal
        # whatever font the viewer's system substitutes.
        tw = round(len(text) * size * 0.5)
        x0 = (w - tw) / 2
        s = i * slot
        typed, hold, gone = s + slot * 0.42, s + slot * 0.86, s + slot * 0.97
        steps = len(text)
        css.append(f"""
.l{i} .clip {{ transform-box: fill-box; transform-origin: left; animation: k{i} {cycle}s linear infinite; }}
.l{i} .caret {{ animation: c{i} {cycle}s linear infinite; }}
@keyframes k{i} {{
  0% {{ transform: scaleX(0); }}
  {s:.2f}% {{ transform: scaleX(0); animation-timing-function: steps({steps}, end); }}
  {typed:.2f}% {{ transform: scaleX(1); }}
  {hold:.2f}% {{ transform: scaleX(1); animation-timing-function: steps({steps // 2}, end); }}
  {gone:.2f}%, 100% {{ transform: scaleX(0); }}
}}
@keyframes c{i} {{
  0%, {s:.2f}% {{ opacity: 0; transform: translateX(0); }}
  {s + 0.01:.2f}% {{ opacity: 1; transform: translateX(0); animation-timing-function: steps({steps}, end); }}
  {typed:.2f}% {{ opacity: 1; transform: translateX({tw}px); }}
  {hold:.2f}% {{ opacity: 1; transform: translateX({tw}px); animation-timing-function: steps({steps // 2}, end); }}
  {gone:.2f}% {{ opacity: 1; transform: translateX(0); }}
  {min(gone + 0.01, 100):.2f}%, 100% {{ opacity: 0; transform: translateX(0); }}
}}""")
        static = "static" if i == 1 else "hidden"
        body.append(f"""
<g class="l{i} {static}">
  <clipPath id="c{i}"><rect class="clip" x="{x0 - 2:.1f}" y="0" width="{tw + 4}" height="{h}"/></clipPath>
  <text x="{x0:.1f}" y="{h / 2 + 8}" textLength="{tw}" lengthAdjust="spacing" clip-path="url(#c{i})">{escape(text)}</text>
  <rect class="caret" x="{x0 + 1:.1f}" y="{h / 2 - 13}" width="2" height="26" fill="{t.accent}"/>
</g>""")
    style = f"""
text {{ font: 500 {size}px {SANS}; fill: {t.accent}; }}
{"".join(css)}
@media (prefers-reduced-motion: reduce) {{
  .hidden {{ display: none; }}
  .static .caret {{ display: none; }}
}}
"""
    return svg(w, h, " | ".join(lines), "".join(body), style)


# --- data -----------------------------------------------------------------------------
def predict_demo() -> tuple[np.ndarray, np.ndarray, dict]:
    import onnxruntime as ort

    meta = json.loads((ROOT / "ml" / "models" / "model.json").read_text())
    session = ort.InferenceSession(
        str(ROOT / "ml" / "models" / "somnus.onnx"), providers=["CPUExecutionProvider"]
    )
    x, _, _ = load_edf_epochs(DEMO / "demo_night.edf")
    seq_len = int(meta["seq_len"])
    stride = int(meta.get("stride", max(1, seq_len // 2)))
    probs = predict_night(
        normalize_recording(x),
        lambda b: np.asarray(session.run(["logits"], {"eeg": b.astype(np.float32)})[0]),
        seq_len,
        stride=stride,
    )
    expert = np.asarray(json.loads((DEMO / "demo_night.json").read_text())["expert_hypnogram"])
    return probs.argmax(axis=1), expert, meta


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252
        sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    stage_eeg = json.loads((ROOT / "frontend" / "public" / "data" / "stage-eeg.json").read_text())
    demo_meta = json.loads((DEMO / "demo_night.json").read_text())
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())["somnusnet"]

    pred, expert, model_meta = predict_demo()
    agree = evaluate(expert, pred)
    caption = (
        f"{demo_meta['record_id']}, held-out subject: agrees with the expert on "
        f"{agree['accuracy'] * 100:.1f}% of epochs, κ {agree['kappa']:.2f}"
    )
    ms = model_meta.get("export_checks", {}).get("onnx_cpu_ms_per_8h_night") or model_meta.get(
        "onnx_cpu_ms_per_8h_night"
    )
    lines = [
        "Upload an overnight EEG, get the night back as a hypnogram",
        f"Held-out subjects: macro-F1 {metrics['macro_f1']:.3f}, Cohen's κ {metrics['kappa']:.3f}",
        f"Scores an 8-hour night in {ms / 1000:.1f} s on a laptop CPU"
        if ms
        else "Runs on a CPU with ONNX Runtime",
        "Educational project. Not a medical device.",
    ]
    for t in (DARK, LIGHT):
        (OUT / f"banner-{t.name}.svg").write_text(
            banner(t, stage_eeg["examples"], int(stage_eeg["sfreq"])), encoding="utf-8"
        )
        (OUT / f"hypnogram-{t.name}.svg").write_text(
            hypnogram(t, pred, expert, caption), encoding="utf-8"
        )
        (OUT / f"typing-{t.name}.svg").write_text(typing(t, lines), encoding="utf-8")
    print(caption)
    print("\n".join(lines))
    print(f"wrote 6 SVGs to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
