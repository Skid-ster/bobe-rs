"""Compare two PNG renders: size, mean absolute difference and PSNR.

Used to decide whether a proof render is stale against a fresh one.

  python proof/image_diff.py old.png new.png

Exit code 0 always; prints one line. Identical images print `identical`.
"""

import sys

import numpy as np
from PIL import Image


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0


def main(a_path, b_path):
    a, b = load(a_path), load(b_path)
    if a.shape != b.shape:
        print(f"size differs: {a.shape[1]}x{a.shape[0]} vs {b.shape[1]}x{b.shape[0]}")
        return
    if np.array_equal(a, b):
        print("identical")
        return
    mse = float(np.mean((a - b) ** 2))
    psnr = 10.0 * np.log10(1.0 / mse) if mse > 0 else float("inf")
    print(
        f"{a.shape[1]}x{a.shape[0]}: mean |diff| {np.mean(np.abs(a - b)):.4f}, "
        f"max |diff| {np.max(np.abs(a - b)):.3f}, PSNR {psnr:.2f} dB"
    )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python proof/image_diff.py <old.png> <new.png>")
    main(sys.argv[1], sys.argv[2])
