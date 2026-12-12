"""Production server entrypoint for HINCOL AI Smart PPE Monitoring.

Runs a single-process Uvicorn ASGI server (`workers=1`) so CameraManager's
background capture threads, live MJPEG frame buffers, and SQLite writes remain
coordinated within one process. Configure via environment variables or `.env`.
"""

from __future__ import annotations

import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent


def main() -> None:
    os.chdir(ROOT)
    load_dotenv(ROOT / ".env")

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    log_level = os.getenv("LOG_LEVEL", "info").strip().lower() or "info"

    uvicorn.run(
        "backend.main:app",
        host=host,
        port=port,
        workers=1,
        proxy_headers=True,
        forwarded_allow_ips="*",
        log_level=log_level,
        timeout_graceful_shutdown=10,
    )


if __name__ == "__main__":
    main()
