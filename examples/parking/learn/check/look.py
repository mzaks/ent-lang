"""A picture of some records of parking.bin (numpy alone): each a square
of 24 m in the vehicle's own frame, ahead to the right. Grey: the truth
along the rays; red: of it what moves; green: kerbs; blue: what the grid
holds; orange: what the cameras report now; black: the body; purple:
the slot. A line for each record says which it is.

  python3 look.py parking.bin out.png [record ...]
"""
import struct
import sys
import zlib
import numpy as np
import data

SIDE, ACROSS = 480, 24.0


def png(path, img):
    h, w, _ = img.shape
    raw = b"".join(b"\0" + img[r].tobytes() for r in range(h))

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def dots(img, x, y, colour, size):
    ok = np.isfinite(x) & np.isfinite(y)
    col = ((x[ok] / ACROSS + 0.5) * SIDE).astype(int)
    row = ((0.5 - y[ok] / ACROSS) * SIDE).astype(int)
    for dr in range(-size, size + 1):
        for dc in range(-size, size + 1):
            r, c = row + dr, col + dc
            m = (r >= 0) & (r < SIDE) & (c >= 0) & (c < SIDE)
            img[r[m], c[m]] = colour


def line(img, x0, y0, x1, y1, colour):
    t = np.linspace(0, 1, 400)
    dots(img, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, colour, 0)


d = data.load(sys.argv[1])
which = [int(x) for x in sys.argv[3:]] or list(np.linspace(0, d["n"] - 1, 6).astype(int))
a = np.radians(np.arange(d["dirs"]))
across = (len(which) + 1) // 2
sheet = np.full((2 * SIDE, across * SIDE, 3), 255, np.uint8)
for k, i in enumerate(which):
    img = np.full((SIDE, SIDE, 3), 255, np.uint8)
    img[0, :] = img[:, 0] = 200
    kind = d["kind"][i]
    t, g, tk = d["truth"][i], d["grid"][i], d["truth_kerb"][i]
    dots(img, tk * np.cos(a), tk * np.sin(a), (60, 170, 60), 1)
    dots(img, t * np.cos(a), t * np.sin(a), (150, 150, 150), 2)
    mv = d["who"][i] > 0
    dots(img, (t * np.cos(a))[mv], (t * np.sin(a))[mv], (220, 30, 30), 2)
    dots(img, g * np.cos(a), g * np.sin(a), (30, 90, 220), 1)
    hl, hw = data.HALF[kind]
    for p, q in [((-hl, -hw), (hl, -hw)), ((hl, -hw), (hl, hw)), ((hl, hw), (-hl, hw)), ((-hl, hw), (-hl, -hw)),
                 ((0, 0), (hl, 0))]:
        line(img, p[0], p[1], q[0], q[1], (0, 0, 0))
    x, y, h = d["pose"][i]
    mx, my = x + data.MIDDLE[kind] * np.cos(h), y + data.MIDDLE[kind] * np.sin(h)
    sx, sy, sh, sl, sw = d["slot"][i]
    c = np.array([[-sl / 2, -sw / 2], [sl / 2, -sw / 2], [sl / 2, sw / 2], [-sl / 2, sw / 2], [-sl / 2, -sw / 2]])
    wx = sx + c[:, 0] * np.cos(sh) - c[:, 1] * np.sin(sh) - mx
    wy = sy + c[:, 0] * np.sin(sh) + c[:, 1] * np.cos(sh) - my
    bx, by = wx * np.cos(h) + wy * np.sin(h), wy * np.cos(h) - wx * np.sin(h)
    for j in range(4):
        line(img, bx[j], by[j], bx[j + 1], by[j + 1], (150, 60, 200))
    sheet[(k % 2) * SIDE:(k % 2 + 1) * SIDE, (k // 2) * SIDE:(k // 2 + 1) * SIDE] = img
    print(f"column {k // 2 + 1} row {k % 2 + 1}: record {i}, episode {d['episode'][i]}, {d['clock'][i]:.1f} s, "
          f"gap {d['gap'][i]:.2f} m, the grid says {d['reads'][i]:.2f}")
png(sys.argv[2], sheet)
