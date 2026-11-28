"""Draws the latents' two leading principal components (latents.bin,
examples/jepa/learn_map.ent) as two pictures side by side, each frame a
dot: on the left coloured by his column (blue at the left of the maze,
red at the right), on the right by his row (blue at the top, red at the
bottom). Written as a PNG, with numpy and the standard library only.

    python3 examples/jepa/check/layout.py latents.bin layout.png
"""
import struct
import sys
import zlib

import numpy as np


def png(path, rgb):
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(kind, data):
        c = kind + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 9)))
        f.write(chunk(b"IEND", b""))


def colour(t):
    # blue - green - red
    t = np.clip(t, 0, 1)
    r = np.clip(2 * t - 1, 0, 1)
    b = np.clip(1 - 2 * t, 0, 1)
    g = 1 - r - b
    return (np.stack([r, g, b], 1) * 230 + 25).astype(np.uint8)


def main():
    data = open(sys.argv[1], "rb").read()
    dim, frames = struct.unpack_from("<2I", data, 4)
    places = np.frombuffer(data, np.uint8, frames * 3, 12).reshape(frames, 3)
    z = np.frombuffer(data, "<f4", frames * dim, 12 + frames * 3).reshape(frames, dim).astype(float)
    c = z - z.mean(0)
    eig, vec = np.linalg.eigh(np.cov(c.T))
    pcs = c @ vec[:, np.argsort(eig)[::-1][:2]]
    size = 400
    lo, hi = pcs.min(0), pcs.max(0)
    xy = ((pcs - lo) / np.maximum(hi - lo, 1e-9) * (size - 9) + 4).astype(int)
    img = np.full((size, 2 * size + 10, 3), 255, np.uint8)
    for half, (t, n) in enumerate(((places[:, 0], 27.0), (places[:, 1], 30.0))):
        col = colour(t / n)
        x0 = half * (size + 10)
        for (x, y), cl in zip(xy, col):
            img[size - 1 - y - 1:size - 1 - y + 2, x0 + x - 1:x0 + x + 2] = cl
    png(sys.argv[2], img)


main()
