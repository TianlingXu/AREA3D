#!/usr/bin/env python3
"""Resize images. Usage: python scripts/dataset/resize_images.py <src_dir> [dst_dir]"""
import argparse
from pathlib import Path
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description="Resize images to square")
    parser.add_argument("src_dir", type=Path)
    parser.add_argument("dst_dir", type=Path, nargs="?", default=None)
    parser.add_argument("--size", type=int, default=518)
    args = parser.parse_args()

    src_dir = args.src_dir
    dst_dir = args.dst_dir or src_dir
    dst_dir.mkdir(parents=True, exist_ok=True)

    valid_ext = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    count = 0
    for p in sorted(src_dir.iterdir()):
        if p.suffix.lower() not in valid_ext or not p.is_file():
            continue
        with Image.open(p) as im:
            im = im.convert("RGB").resize((args.size, args.size), Image.Resampling.LANCZOS)
            im.save(dst_dir / p.name)
            count += 1
    print(f"Done. resized {count} images -> {dst_dir}")


if __name__ == "__main__":
    main()
