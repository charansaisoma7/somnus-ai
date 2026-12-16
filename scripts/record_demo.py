"""Record ``docs/assets/demo.gif``: a scripted walk through the running web app.

Needs the stack running (``make up``, or ``make serve`` + ``make web``) and
Playwright:

    pip install playwright pillow
    playwright install chromium          # or pass --channel chrome to use Chrome
    python scripts/record_demo.py --url http://localhost:3000

The walk: landing page hero -> "Try the demo night" -> processing -> results
dashboard (hypnogram draws in) -> hover and pick an epoch -> step through EEG
epochs -> stage summary. Frames are screenshots taken at ``--fps``; each frame
keeps its real on-screen time, so the GIF plays at the speed of the app.
"""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]

# Headless screenshots carry no mouse pointer; draw one so hovers and clicks read.
POINTER_JS = """
addEventListener('DOMContentLoaded', () => {
  const c = document.createElement('div');
  c.style.cssText = 'position:fixed;z-index:2147483647;pointer-events:none;width:16px;' +
    'height:16px;margin:-8px 0 0 -8px;border-radius:50%;background:rgba(255,255,255,.9);' +
    'box-shadow:0 0 0 2px rgba(10,16,48,.55),0 2px 8px rgba(0,0,0,.4);left:-40px;top:-40px;' +
    'transition:transform .12s';
  document.body.appendChild(c);
  addEventListener('mousemove', (e) => {
    c.style.left = e.clientX + 'px';
    c.style.top = e.clientY + 'px';
  }, true);
  addEventListener('mousedown', () => { c.style.transform = 'scale(.65)'; }, true);
  addEventListener('mouseup', () => { c.style.transform = ''; }, true);
});
"""


# Stage colours from frontend/src/app/globals.css (dark and light), accent, white.
KEEP: list[tuple[int, int, int]] = [
    (245, 181, 68),
    (94, 200, 242),
    (130, 150, 250),
    (124, 77, 219),
    (167, 139, 250),
    (240, 107, 176),
    (176, 116, 0),
    (10, 127, 176),
    (76, 106, 224),
    (75, 42, 154),
    (192, 44, 122),
    (138, 143, 247),
    (76, 82, 217),
    (255, 255, 255),
    (232, 234, 248),
]


class Recorder:
    def __init__(self, page: Page, fps: float):
        self.page = page
        self.interval = 1.0 / fps
        self.frames: list[tuple[bytes, float]] = []

    def shoot(self) -> None:
        self.frames.append((self.page.screenshot(type="png"), time.monotonic()))

    def hold(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            t0 = time.monotonic()
            self.shoot()
            time.sleep(max(0.0, self.interval - (time.monotonic() - t0)))

    def until(self, done, timeout: float = 30.0) -> None:  # type: ignore[no-untyped-def]
        end = time.monotonic() + timeout
        while not done():
            if time.monotonic() > end:
                raise TimeoutError("demo step did not finish in time")
            self.hold(self.interval)


def glide(page: Page, rec: Recorder, x: float, y: float, frames: int = 6) -> None:
    """Move the (drawn) pointer to x, y over a few recorded frames."""
    for _ in range(frames):
        page.mouse.move(x, y, steps=3)
        rec.shoot()


def walk(page: Page, rec: Recorder, url: str) -> None:
    page.goto(url, wait_until="networkidle")
    page.mouse.move(600, 300)
    rec.hold(1.0)
    # Landing hero: the EEG recorder walks through the demo night stage by stage.
    page.evaluate("window.scrollTo({top: 330, behavior: 'smooth'})")
    rec.hold(4.5)
    page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
    rec.hold(0.8)

    demo = page.get_by_role("button", name="Try the demo night")
    b = demo.bounding_box()
    assert b is not None
    glide(page, rec, b["x"] + b["width"] / 2, b["y"] + b["height"] / 2)
    demo.click()
    rec.until(lambda: "/results/" in page.url)
    page.wait_for_selector("[role=slider]")
    rec.hold(3.2)  # hypnogram draws in

    chart = page.locator("[role=slider]").first
    box = chart.bounding_box()
    assert box is not None
    y = box["y"] + box["height"] * 0.42
    glide(page, rec, box["x"] + box["width"] * 0.12, y)
    for frac in (0.2, 0.28, 0.36, 0.44, 0.5):
        page.mouse.move(box["x"] + box["width"] * frac, y, steps=4)
        rec.hold(0.35)
    page.mouse.click(box["x"] + box["width"] * 0.5, y)
    rec.hold(0.6)

    nxt = page.get_by_role("button", name="Next epoch")
    nxt.scroll_into_view_if_needed()
    page.evaluate("window.scrollBy({top: -120, behavior: 'instant'})")
    rec.hold(0.8)
    b = nxt.bounding_box()
    assert b is not None
    glide(page, rec, b["x"] + b["width"] / 2, b["y"] + b["height"] / 2)
    for _ in range(3):
        nxt.click()
        rec.hold(0.9)
    page.mouse.move(b["x"] - 400, b["y"] + 300, steps=6)

    page.evaluate("window.scrollBy({top: 520, behavior: 'smooth'})")
    rec.hold(2.2)


def to_gif(frames: list[tuple[bytes, float]], out: Path, width: int) -> None:
    images: list[Image.Image] = []
    durations: list[int] = []
    last: bytes | None = None
    for i, (png, t) in enumerate(frames):
        nxt = frames[i + 1][1] if i + 1 < len(frames) else t + 1.5
        ms = max(40, round((nxt - t) * 1000))
        if png == last:  # unchanged screen: extend the previous frame
            durations[-1] += ms
            continue
        last = png
        im = Image.open(io.BytesIO(png)).convert("RGB")
        im = im.resize((width, round(im.height * width / im.width)), Image.Resampling.LANCZOS)
        images.append(im)
        durations.append(ms)
    # One palette for every frame keeps colours steady. Build it from a mosaic of
    # all frames so colours that appear late (stage colours) get palette slots.
    tile_w, tile_h = 160, round(160 * images[0].height / images[0].width)
    cols = 12
    mosaic = Image.new("RGB", (tile_w * cols, tile_h * ((len(images) + cols - 1) // cols)))
    for i, im in enumerate(images):
        mosaic.paste(im.resize((tile_w, tile_h)), ((i % cols) * tile_w, (i // cols) * tile_h))
    learned = mosaic.quantize(colors=256 - len(KEEP), method=Image.Quantize.MEDIANCUT)
    flat = (learned.getpalette() or [])[: 3 * (256 - len(KEEP))]
    for rgb in KEEP:  # exact slots for the stage colours, which median cut washes out
        flat += list(rgb)
    palette = Image.new("P", (1, 1))
    palette.putpalette(flat + [0] * (768 - len(flat)))
    frames_p = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    out.parent.mkdir(parents=True, exist_ok=True)
    frames_p[0].save(
        out,
        save_all=True,
        append_images=frames_p[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=1,
    )
    total = sum(durations) / 1000
    print(f"{out}: {len(frames_p)} frames, {total:.1f} s, {out.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://localhost:3000")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "assets" / "demo.gif")
    ap.add_argument("--theme", choices=["dark", "light"], default="dark")
    ap.add_argument("--viewport", default="1200x760", help="WIDTHxHEIGHT of the browser")
    ap.add_argument("--gif-width", type=int, default=880, help="GIF width in pixels")
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--channel", default=None, help="browser channel, e.g. 'chrome' or 'msedge'")
    args = ap.parse_args()
    vw, vh = (int(v) for v in args.viewport.lower().split("x"))

    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel)
        ctx = browser.new_context(
            viewport={"width": vw, "height": vh},
            device_scale_factor=1,
            color_scheme=args.theme,
            reduced_motion="no-preference",
        )
        ctx.add_init_script(f"localStorage.setItem('theme', '{args.theme}')")
        ctx.add_init_script(POINTER_JS)
        page = ctx.new_page()
        rec = Recorder(page, args.fps)
        try:
            walk(page, rec, args.url.rstrip("/") + "/")
        finally:
            browser.close()
    to_gif(rec.frames, args.out, args.gif_width)


if __name__ == "__main__":
    main()
