"""
CMPT 365 Project 2: Mini-Photoshop
Pravit Hundal (301637873)

Run:  python mini_photoshop.py   (Python 3.8+, only the standard library is used)
"""
import math
import os
import struct
import tkinter as tk
from tkinter import filedialog, messagebox


# ---------------------------------------------------------------- BMP parser

def read_bmp(path):
    """Parse a 24-bit uncompressed BMP by hand; return (width, height, rows of (r,g,b))."""
    with open(path, "rb") as f:
        data = f.read()  # read whole file into memory
    if data[0:2] != b"BM":  # check BMP signature
        raise ValueError("Not a BMP file")
    pixel_offset = struct.unpack_from("<I", data, 10)[0]  # where pixel array starts
    dib_size = struct.unpack_from("<I", data, 14)[0]  # info header size
    if dib_size < 40:
        raise ValueError("Unsupported BMP header (need BITMAPINFOHEADER or newer)")
    width, height = struct.unpack_from("<ii", data, 18)  # signed width/height
    bpp = struct.unpack_from("<H", data, 28)[0]  # bits per pixel
    compression = struct.unpack_from("<I", data, 30)[0]  # compression method
    if bpp != 24:
        raise ValueError(f"Only 24-bit BMP supported (file is {bpp}-bit)")
    if compression != 0:
        raise ValueError("Only uncompressed (BI_RGB) BMP supported")
    top_down = height < 0  # negative height means rows stored top to bottom
    height = abs(height)
    stride = (width * 3 + 3) // 4 * 4  # each row padded to a multiple of 4 bytes
    rows = []
    for y in range(height):
        start = pixel_offset + y * stride  # byte offset of this stored row
        row = []
        for x in range(width):
            b, g, r = data[start + 3 * x:start + 3 * x + 3]  # pixels stored as B,G,R
            row.append((r, g, b))
        rows.append(row)
    if not top_down:
        rows.reverse()  # default BMP is bottom-up, flip to top-down
    return width, height, rows


# ---------------------------------------------------------------- grayscale

def to_grayscale(rows):
    """Convert RGB rows to gray rows using the luma formula Y = 0.299R + 0.587G + 0.114B."""
    return [[min(255, int(0.299 * r + 0.587 * g + 0.114 * b + 0.5)) for (r, g, b) in row]  # round to nearest
            for row in rows]


# ---------------------------------------------------------------- ordered dithering

BAYER_4 = [[0, 8, 2, 10],  # 4x4 Bayer dither matrix (thresholds 0..15)
           [12, 4, 14, 6],
           [3, 11, 1, 9],
           [15, 7, 13, 5]]


def ordered_dither(gray, matrix=BAYER_4):
    """Ordered dithering: compare each scaled pixel with the matrix entry at (y mod n, x mod n)."""
    n = len(matrix)  # matrix size
    top = n * n  # pixel scaled to 0..n*n (n*n + 1 gray levels per cell)
    out = []
    for y, row in enumerate(gray):
        d_row = matrix[y % n]  # matrix row for this image row
        out.append([255 if (v * top + 127) // 255 > d_row[x % n] else 0  # round to nearest level, white if above threshold
                    for x, v in enumerate(row)])
    return out


# ---------------------------------------------------------------- auto level

def histogram(values):
    """Count how many times each value 0..255 appears."""
    h = [0] * 256  # one bin per intensity
    for v in values:
        h[v] += 1  # add to its bin
    return h


def find_limits(hist, clip):
    """Return (low, high): the values where clip fraction of pixels sit below / above."""
    total = sum(hist)  # number of pixels
    cut = total * clip  # pixels to ignore at each end
    low, acc = 0, 0
    for v in range(256):  # walk up from dark end
        acc += hist[v]
        if acc > cut:
            low = v
            break
    high, acc = 255, 0
    for v in range(255, -1, -1):  # walk down from bright end
        acc += hist[v]
        if acc > cut:
            high = v
            break
    return low, high


def auto_level(rows, clip=0.005):
    """Stretch each channel so its [low, high] range (ignoring clip at each end) fills 0..255."""
    luts, limits = [], []
    for c in range(3):  # R, G, B handled separately
        hist = histogram(p[c] for row in rows for p in row)  # channel histogram
        low, high = find_limits(hist, clip)  # robust min and max
        limits.append((low, high))
        if high <= low:  # flat channel, leave unchanged
            luts.append(list(range(256)))
            continue
        scale = 255.0 / (high - low)  # stretch factor
        luts.append([min(255, max(0, int((v - low) * scale + 0.5))) for v in range(256)])  # lookup table
    lr, lg, lb = luts
    out = [[(lr[r], lg[g], lb[b]) for (r, g, b) in row] for row in rows]  # apply tables to every pixel
    return out, limits


# ---------------------------------------------------------------- DCT of Y channel

N = 8  # DCT block size
DCT_T = [[(math.sqrt(0.5) if u == 0 else 1.0) / 2 * math.cos((2 * i + 1) * u * math.pi / 16)  # C(u)/2 cos(...)
          for i in range(N)] for u in range(N)]


def dct_1d(vec):
    """8-point 1D DCT: F(u) = C(u)/2 * sum f(i) cos((2i+1)u*pi/16)."""
    return [sum(t[i] * vec[i] for i in range(N)) for t in DCT_T]


def dct_2d_block(block):
    """2D DCT of one 8x8 block: 1D DCT on rows, then on columns (separable)."""
    rows = [dct_1d(r) for r in block]  # transform each row
    cols = [dct_1d([rows[i][u] for i in range(N)]) for u in range(N)]  # transform each column
    return [[cols[u][v] for u in range(N)] for v in range(N)]  # transpose back to [v][u]


def dct_y_channel(gray):
    """Split Y into 8x8 blocks (edges padded by copying), shift by -128, and DCT each block."""
    h, w = len(gray), len(gray[0])
    ph, pw = (h + 7) // 8 * 8, (w + 7) // 8 * 8  # round size up to multiple of 8
    padded = [[gray[min(y, h - 1)][min(x, w - 1)] - 128 for x in range(pw)] for y in range(ph)]  # level shift
    coeffs = [[0.0] * pw for _ in range(ph)]
    for by in range(0, ph, N):  # each block row
        for bx in range(0, pw, N):  # each block column
            block = [padded[by + i][bx:bx + N] for i in range(N)]  # cut 8x8 block
            F = dct_2d_block(block)
            for i in range(N):
                coeffs[by + i][bx:bx + N] = F[i]  # store coefficients in place
    return coeffs


def dct_to_image(coeffs):
    """Map |F| to 0..255 with a log scale so small AC values are still visible."""
    peak = max(abs(v) for row in coeffs for v in row)  # largest magnitude (usually a DC term)
    k = 255.0 / math.log(1 + peak) if peak > 0 else 0  # log scale factor
    return [[int(k * math.log(1 + abs(v)) + 0.5) for v in row] for row in coeffs]


# ---------------------------------------------------------------- GUI

def to_photo(rows, gray=False):
    """Build a Tk PhotoImage from pixel rows (display only, no processing)."""
    h, w = len(rows), len(rows[0])
    img = tk.PhotoImage(width=w, height=h)  # empty image of the right size
    if gray:
        data = " ".join("{" + " ".join("#%02x%02x%02x" % (v, v, v) for v in row) + "}" for row in rows)
    else:
        data = " ".join("{" + " ".join("#%02x%02x%02x" % p for p in row) + "}" for row in rows)
    img.put(data, to=(0, 0))  # fill all pixels in one call
    return img


class MiniPhotoshop:
    GAP = 20  # space between side-by-side images
    LABEL_H = 22  # height reserved for captions

    def __init__(self, root):
        self.root = root
        root.title("Mini-Photoshop")
        menubar = tk.Menu(root)  # top menu bar
        core = tk.Menu(menubar, tearoff=0)  # "Core Operations" drop-down
        core.add_command(label="Open File", command=self.open_file)
        core.add_command(label="Exit", command=root.destroy)  # quit program
        core.add_separator()
        core.add_command(label="Ordered Dithering", command=self.do_dither)
        core.add_command(label="Auto Level", command=self.do_auto_level)
        core.add_command(label="DCT of Y Channel", command=self.do_dct)
        menubar.add_cascade(label="Core Operations", menu=core)
        root.config(menu=menubar)
        self.info = tk.Label(root, text="Use Core Operations > Open File to load a .bmp", anchor="w")
        self.info.pack(fill="x", padx=5, pady=5)  # status line
        self.canvas = tk.Canvas(root, width=400, height=300, bg="gray80", highlightthickness=0)
        self.canvas.pack(padx=5, pady=5)
        self.photos = []  # keep references so Tk doesn't garbage-collect images
        self.rows = None  # current RGB pixels
        self.name = ""

    # ---- display helpers

    def show(self, panels):
        """Clear the canvas, resize it, and draw one or more (caption, photo) panels side by side."""
        self.canvas.delete("all")  # clear previous image(s)
        self.photos = [p for _, p in panels]  # hold references
        top = self.LABEL_H if len(panels) > 1 else 0  # captions only for pairs
        width = sum(p.width() for p in self.photos) + self.GAP * (len(panels) - 1)
        height = max(p.height() for p in self.photos) + top
        self.canvas.config(width=width, height=height)  # fit canvas to new content
        x = 0
        for caption, photo in panels:
            if top:
                self.canvas.create_text(x + photo.width() // 2, top // 2, text=caption)  # caption above
            self.canvas.create_image(x, top, anchor="nw", image=photo)  # draw image
            x += photo.width() + self.GAP  # next panel position
        self.root.geometry("")  # let the window shrink/grow to fit

    def need_image(self):
        """Warn if no image is loaded yet."""
        if self.rows is None:
            messagebox.showinfo("No image", "Open a .bmp file first.")
            return False
        return True

    def busy(self, on):
        """Show a wait cursor during long operations."""
        self.root.config(cursor="watch" if on else "")
        self.root.update_idletasks()

    # ---- menu actions

    def open_file(self):
        path = filedialog.askopenfilename(title="Open BMP file",
                                          filetypes=[("BMP files", "*.bmp"), ("All files", "*.*")])
        if not path:
            return  # user cancelled
        try:
            w, h, rows = read_bmp(path)  # custom parser
        except Exception as e:
            messagebox.showerror("Cannot open file", str(e))
            return
        self.rows, self.name = rows, os.path.basename(path)
        self.show([("Original", to_photo(rows))])  # single image, old one cleared
        self.info.config(text=f"{self.name}   {w} x {h}   24-bit uncompressed BMP")

    def do_dither(self):
        if not self.need_image():
            return
        self.busy(True)
        gray = to_grayscale(self.rows)  # step 1: grayscale
        dith = ordered_dither(gray)  # step 2: 4x4 Bayer dithering
        self.show([("Grayscale", to_photo(gray, gray=True)),
                   ("Ordered Dithering (4x4 Bayer)", to_photo(dith, gray=True))])
        self.busy(False)
        self.info.config(text=f"{self.name}   Ordered dithering with a 4x4 Bayer matrix (17 gray levels)")

    def do_auto_level(self):
        if not self.need_image():
            return
        self.busy(True)
        out, limits = auto_level(self.rows)  # per-channel stretch
        self.show([("Original", to_photo(self.rows)), ("Auto Level", to_photo(out))])
        self.busy(False)
        lim = "  ".join(f"{c}: {lo}-{hi}" for c, (lo, hi) in zip("RGB", limits))
        self.info.config(text=f"{self.name}   Auto level, 0.5% clipped each end. Input ranges stretched to 0-255:  {lim}")

    def do_dct(self):
        if not self.need_image():
            return
        self.busy(True)
        gray = to_grayscale(self.rows)  # Y channel
        coeffs = dct_y_channel(gray)  # 8x8 block DCT
        self.show([("Y Channel", to_photo(gray, gray=True)),
                   ("DCT of Y (8x8 blocks, log |F|)", to_photo(dct_to_image(coeffs), gray=True))])
        self.busy(False)
        self.info.config(text=f"{self.name}   8x8 block DCT of Y, shown as log(1+|F|) scaled to 0-255")


if __name__ == "__main__":
    root = tk.Tk()
    MiniPhotoshop(root)
    root.mainloop()
