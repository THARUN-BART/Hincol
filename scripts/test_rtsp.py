"""Fast RTSP stream tester checking both UDP and TCP transports for Tiandy / OEM NVRs.

Run:
    .venv\\Scripts\\python.exe scripts/test_rtsp.py
"""

from __future__ import annotations

import getpass
import os
import urllib.parse

import cv2


def probe(url: str, transport: str) -> tuple[bool, bool, tuple[int, int] | None]:
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{transport}|stimeout;5000000"
    cap = cv2.VideoCapture()
    cap.setExceptionMode(False)
    cap.open(
        url,
        cv2.CAP_FFMPEG,
        [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
            5000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC,
            5000,
        ],
    )
    opened = cap.isOpened()
    ok, frame = cap.read() if opened else (False, None)
    cap.release()
    dims = (frame.shape[1], frame.shape[0]) if (ok and frame is not None) else None
    return opened, ok, dims


def main() -> None:
    ip = input("Camera/NVR IP [192.168.1.101]: ").strip() or "192.168.1.101"
    port = input("RTSP Port [554]: ").strip() or "554"
    user = input("Username [ppview]: ").strip() or "ppview"
    password = getpass.getpass("Password (hidden while typing): ")
    channel = input("Channel number [6]: ").strip() or "6"

    enc_user = urllib.parse.quote(user, safe="")
    enc_pass = urllib.parse.quote(password, safe="")
    ch_int = int(channel) if channel.isdigit() else 6

    candidate_paths = [
        f"/{ch_int}/2",
        f"/{ch_int}/1",
        "/1/2",
        "/1/1",
        f"/ch{ch_int:02d}_1",
        f"/Streaming/Channels/{ch_int}02",
        f"/cam/realmonitor?channel={ch_int}&subtype=1",
    ]

    print(f"\nTesting RTSP (UDP & TCP, 5s timeout) on {ip}:{port} ...")
    for transport in ("udp", "tcp"):
        print(f"\n--- Transport: {transport.upper()} ---")
        for path in candidate_paths:
            url = f"rtsp://{enc_user}:{enc_pass}@{ip}:{port}{path}"
            opened, ok, dims = probe(url, transport)
            if opened and ok and dims:
                print(f"  [SUCCESS] ({transport}) {path}  {dims[0]}x{dims[1]}")
                print(f"\nWorking URL: rtsp://{enc_user}:<YOUR_PASSWORD>@{ip}:{port}{path}")
                return
            print(f"  [failed ] ({transport}) {path}  (opened={opened}, frame={ok})")

    print("\nNo stream returned frames. Check Digital Channel IP or RTSP settings in NETVIDEO.")


if __name__ == "__main__":
    main()
