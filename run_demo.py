"""One-click VS Code demonstration launcher for HINCOL AI Smart PPE Monitoring.

Open this file in VS Code and click the Run (▶) button or press F5.
It ensures sample media exists, launches the FastAPI dashboard on port 8000,
and opens http://127.0.0.1:8000 in your default browser.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def ensure_sample_media() -> None:
    samples_dir = ROOT / "data" / "samples"
    expected = samples_dir / "sample_gate_feed.mp4"
    if not expected.exists():
        print("[HINCOL AI] Generating demo images and sample videos in data/samples/ ...")
        from scripts.generate_demo_media import generate_samples

        created = generate_samples(samples_dir)
        print(f"[HINCOL AI] Generated {len(created)} sample file(s).")


def open_browser_later(url: str, delay: float = 1.8) -> None:
    def _open() -> None:
        time.sleep(delay)
        webbrowser.open(url)

    threading.Thread(target=_open, daemon=True).start()


def main() -> None:
    os.chdir(ROOT)
    ensure_sample_media()

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    url = f"http://{host}:{port}"

    print("=" * 60)
    print("  HINCOL AI - Smart PPE Monitoring Demonstration Server")
    print(f"  Dashboard URL : {url}")
    print(f"  API Docs URL  : {url}/docs")
    print("  Press CTRL+C in the terminal to stop the server.")
    print("=" * 60)

    open_browser_later(url)
    uvicorn.run("backend.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
