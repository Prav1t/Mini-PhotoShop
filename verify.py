"""
Checks for mini_photoshop.py against independent references.
Needs Pillow and NumPy (only used here for testing, not by the app).
Run:  python verify.py samples/*.bmp
"""
import sys
import time
import numpy as np
from PIL import Image
import mini_photoshop as mp


def check(path):
    print(f"\n== {path}")
    w, h, rows = mp.read_bmp(path)
    ref = np.asarray(Image.open(path).convert("RGB"))  # Pillow decode as reference
    mine = np.array(rows, dtype=np.uint8)
    print(f"  parser      {w}x{h}, identical to Pillow: {np.array_equal(mine, ref)}")

    gray = np.array(mp.to_grayscale(rows))
    y_ref = np.floor(ref @ [0.299, 0.587, 0.114] + 0.5).clip(0, 255)  # luma formula in NumPy
    print(f"  grayscale   max diff vs formula: {np.abs(gray - y_ref).max():.0f}")

    dith = np.array(mp.ordered_dither(gray.tolist()))
    print(f"  dithering   only 0/255: {set(np.unique(dith)) <= {0, 255}},"
          f" mean gray {gray.mean():.1f} vs dithered {dith.mean():.1f}")
    flat = mp.ordered_dither([[128] * 4] * 4)  # mid-gray should give a half-on pattern
    print(f"  dithering   4x4 block of gray 128 -> {sum(v == 255 for r in flat for v in r)}/16 white")

    out, lim = mp.auto_level(rows)
    out = np.array(out)
    for c, name in enumerate("RGB"):
        before = np.percentile(ref[..., c], [0.5, 99.5])
        after = np.percentile(out[..., c], [0.5, 99.5])
        print(f"  auto level  {name}: limits {lim[c]}, 0.5/99.5 pct before {before.astype(int)} after {after.astype(int)}")

    t = time.time()
    coeffs = np.array(mp.dct_y_channel(gray.tolist()))
    dt = time.time() - t
    ph, pw = coeffs.shape
    padded = np.pad(gray, ((0, ph - h), (0, pw - w)), mode="edge") - 128  # same edge padding
    u = np.arange(8)
    T = np.sqrt(2 / 8) * np.cos((2 * u[None, :] + 1) * u[:, None] * np.pi / 16)  # orthonormal DCT-II matrix
    T[0] /= np.sqrt(2)
    blocks = padded.reshape(ph // 8, 8, pw // 8, 8).transpose(0, 2, 1, 3)
    ref_c = (T @ blocks @ T.T).transpose(0, 2, 1, 3).reshape(ph, pw)  # reference block DCT
    back = (T.T @ coeffs.reshape(ph // 8, 8, pw // 8, 8).transpose(0, 2, 1, 3) @ T)  # inverse DCT
    back = back.transpose(0, 2, 1, 3).reshape(ph, pw)
    print(f"  DCT         {ph // 8}x{pw // 8} blocks in {dt:.2f}s, max diff vs NumPy: {np.abs(coeffs - ref_c).max():.2e},"
          f" inverse DCT max error: {np.abs(back - padded).max():.2e}")
    print(f"  DCT         block (0,0) DC = {coeffs[0, 0]:.1f}, 8 x block mean = {8 * padded[:8, :8].mean():.1f}")


for p in sys.argv[1:]:
    check(p)
