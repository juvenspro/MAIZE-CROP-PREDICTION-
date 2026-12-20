"""
Optional helper for very large Kaggle datasets.

Example:
    python tools/import_dataset.py \
        --healthy "C:\Dataset\Healthy" \
        --infected "C:\Dataset\Common_Rust" "C:\Dataset\Blight" "C:\Dataset\Gray_Leaf_Spot"

All images in --infected folders are grouped into the single Infected class,
matching this research project.
"""

import argparse
import uuid
from pathlib import Path

from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parents[1]
HEALTHY_OUT = BASE_DIR / "data" / "healthy"
INFECTED_OUT = BASE_DIR / "data" / "infected"

SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def import_folder(source, destination):
    source = Path(source)
    if not source.exists():
        print(f"SKIP: folder not found: {source}")
        return 0, 0

    saved = 0
    failed = 0

    for p in source.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in SUPPORTED:
            continue

        try:
            image = Image.open(p).convert("RGB")
            filename = f"{p.stem[:60]}_{uuid.uuid4().hex[:10]}.jpg"
            image.save(destination / filename, format="JPEG", quality=95)
            saved += 1
        except (UnidentifiedImageError, OSError, ValueError):
            failed += 1

    return saved, failed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--healthy", required=True, help="Folder containing Healthy maize leaf images")
    parser.add_argument(
        "--infected",
        required=True,
        nargs="+",
        help="One or more folders containing infected/disease maize leaf images",
    )
    args = parser.parse_args()

    HEALTHY_OUT.mkdir(parents=True, exist_ok=True)
    INFECTED_OUT.mkdir(parents=True, exist_ok=True)

    h_saved, h_failed = import_folder(args.healthy, HEALTHY_OUT)
    print(f"Healthy: saved={h_saved}, failed={h_failed}")

    total_saved = 0
    total_failed = 0
    for folder in args.infected:
        saved, failed = import_folder(folder, INFECTED_OUT)
        total_saved += saved
        total_failed += failed
        print(f"Infected folder {folder}: saved={saved}, failed={failed}")

    print(f"Total infected: saved={total_saved}, failed={total_failed}")
    print("Finished. Start app.py, open /train, and train the CNN.")


if __name__ == "__main__":
    main()
