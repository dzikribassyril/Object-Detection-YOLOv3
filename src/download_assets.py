from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ASSETS = {
    "models/yolov3/yolov3.cfg": [
        "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg",
    ],
    "models/yolov3/yolov3.weights": [
        "https://pjreddie.com/media/files/yolov3.weights",
        "https://sourceforge.net/projects/yolov3.mirror/files/v8/yolov3.weights/download",
    ],
    "images/dog.jpg": [
        "https://raw.githubusercontent.com/pjreddie/darknet/master/data/dog.jpg",
    ],
}


def download(url: str, destination: Path, force: bool = False) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and destination.stat().st_size > 0 and not force:
        print(f"[skip] {destination.relative_to(PROJECT_ROOT)} already exists")
        return

    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    print(f"[download] {url}")
    print(f"           -> {destination.relative_to(PROJECT_ROOT)}")

    try:
        with urllib.request.urlopen(request) as response, destination.open("wb") as file:
            total = response.headers.get("Content-Length")
            total_size = int(total) if total else None
            downloaded = 0
            chunk_size = 1024 * 1024

            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                file.write(chunk)
                downloaded += len(chunk)
                if total_size:
                    percent = downloaded * 100 / total_size
                    print(f"\r           {downloaded / (1024 * 1024):7.1f} MB ({percent:5.1f}%)", end="")

            if total_size:
                print()
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not download {url}: {exc}") from exc


def download_from_any(urls: list[str], destination: Path, force: bool = False) -> None:
    last_error: RuntimeError | None = None

    for url in urls:
        try:
            download(url, destination, force=force)
            return
        except RuntimeError as exc:
            last_error = exc
            if destination.exists():
                destination.unlink()
            print(f"[fallback] {exc}")

    if last_error:
        raise last_error


def main() -> int:
    parser = argparse.ArgumentParser(description="Download YOLOv3 model and sample image.")
    parser.add_argument("--force", action="store_true", help="download again even when files exist")
    args = parser.parse_args()

    for relative_path, urls in ASSETS.items():
        download_from_any(urls, PROJECT_ROOT / relative_path, force=args.force)

    print("\nAssets are ready.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
