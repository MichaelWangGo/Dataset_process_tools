from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable, List

import numpy as np

try:
    from PIL import Image
except ImportError as exc:
    raise SystemExit(
        "Pillow is required. Install with: pip install pillow"
    ) from exc


def find_images(root: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return [p for p in sorted(root.iterdir()) if p.is_file() and p.suffix.lower() in exts]


def to_binary_mask(img: Image.Image) -> Image.Image:
    # Normalize to RGB to ensure 3 channels.
    rgb = img.convert("RGB")
    arr = np.asarray(rgb)  # H x W x 3, dtype=uint8 or similar
    # Non-black => white (255); black => 0
    non_black = np.any(arr != 0, axis=2)
    mask = (non_black.astype(np.uint8) * 255)
    return Image.fromarray(mask, mode="L")


def process_directory(input_dir: str, output_dir: str) -> None:
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    images = find_images(input_dir)
    if not images:
        print(f"No images found in {input_dir}")
        return

    count = 0
    for src in images:
        try:
            with Image.open(src) as im:
                mask = to_binary_mask(im)
        except Exception as e:
            print(f"Skip {src.name}: {e}", file=sys.stderr)
            continue

        dst = output_dir / (src.stem + ".png")
        try:
            mask.save(dst)
            count += 1
        except Exception as e:
            print(f"Failed to save {dst.name}: {e}", file=sys.stderr)

    print(f"Saved {count} binary masks to: {output_dir}")


if __name__ == "__main__":

    input_dir = "/workspace/Tracking-Anything-with-DEVA/output/accuracy_ablation_study/p2_8/v5_80/Annotations"
    output_dir = "/workspace/Tracking-Anything-with-DEVA/output/accuracy_ablation_study/p2_8/v5_80/binary_mask_deva_v5"

    process_directory(input_dir, output_dir)
