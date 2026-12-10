#!/usr/bin/env python3
"""Convert the course's P6 .ppm outputs to .png (needs Pillow: pip install pillow).

Usage:  python ppm_to_png.py out04.ppm [more.ppm ...]
"""
import sys
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    sys.exit("Pillow is required:  pip install pillow")


def convert(path: str) -> Path:
    im = Image.open(path)
    out = Path(path).with_suffix(".png")
    im.save(out)
    print(f"{path} -> {out}")
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for p in sys.argv[1:]:
        convert(p)
