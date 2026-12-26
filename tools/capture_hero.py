"""The README image ``demo/hero.gif``: the served demo page, stepped through its first run.

Serves ``demo/`` on a free local port, takes one headless Chrome screenshot per state (the page
reads ``#call=N&cache=off`` from its address) and joins them into one looping GIF. It opens and
closes on the finished run, because a viewer that does not animate shows the first frame.

Usage: uv run python tools/capture_hero.py [--chrome PATH]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_demo  # noqa: E402

DEMO = make_demo.ROOT / "demo"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SIZE = (1200, 780)
COLORS = 48


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass


def states(calls: int) -> list[tuple[str, int]]:
    """(address fragment, milliseconds) per frame."""
    steps = [(f"call={k}&cache=on", 140) for k in range(1, calls)]
    done = f"call={calls}&cache=on"
    return [(done, 1600), *steps, (done, 2200), (f"call={calls}&cache=off", 2200), (done, 1800)]


def shoot(chrome: str, url: str, out: Path) -> Image.Image:
    cmd = [chrome, "--headless=new", "--mute-audio", "--hide-scrollbars", "--disable-gpu"]
    cmd += ["--force-device-scale-factor=1", "--blink-settings=preferredColorScheme=0"]
    cmd += [f"--window-size={SIZE[0]},{SIZE[1]}", "--virtual-time-budget=1500"]
    subprocess.run([*cmd, f"--screenshot={out}", url], check=True, capture_output=True, timeout=60)
    with Image.open(out) as im:
        return im.convert("RGB")


def main() -> int:
    ap = argparse.ArgumentParser(description="Capture the README image from the demo page.")
    ap.add_argument("--chrome", default=CHROME)
    args = ap.parse_args()
    if make_demo.main(["--check"]):
        return 1
    frames = states(len(make_demo.page_data()["runs"][0]["calls"]))
    shots: dict[str, Image.Image] = {}
    handler = partial(Quiet, directory=str(DEMO))
    with (
        ThreadingHTTPServer(("127.0.0.1", 0), handler) as server,
        tempfile.TemporaryDirectory() as t,
    ):
        threading.Thread(target=server.serve_forever, daemon=True).start()
        for state, _ in frames:
            if state not in shots:
                url = f"http://127.0.0.1:{server.server_port}/#{state}"
                shots[state] = shoot(args.chrome, url, Path(t) / "shot.png")
        server.shutdown()
    # One palette for every frame, from the two states that hold every color between them.
    both = Image.new("RGB", (SIZE[0], 2 * SIZE[1]))
    both.paste(shots[frames[0][0]], (0, 0))
    both.paste(shots[frames[-2][0]], (0, SIZE[1]))
    palette = both.quantize(COLORS, dither=Image.Dither.NONE)
    images = [shots[s].quantize(palette=palette, dither=Image.Dither.NONE) for s, _ in frames]
    out = DEMO / "hero.gif"
    images[0].save(
        out,
        save_all=True,
        append_images=images[1:],
        duration=[ms for _, ms in frames],
        loop=0,
        optimize=False,
    )
    print(f"written: demo/hero.gif ({len(frames)} frames, {out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
