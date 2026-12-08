#!/usr/bin/env python3
"""What the see head reads of the held-out frames, a ghost's colour each.

    python3 eyes.py <directory with pacman.bin, latents.bin and see.bin>

learn_map with the ghosts' colours in his sight and its see channel 4 has
the head say a colour's column and row of his sight (predictor.mojo's
see_y); see.bin is its rows, latents.bin the latents of the frames it did
not learn from. Said of a colour: the column and the row with the most,
if both are a half or more. Against the record's columns and rows: in his
sight and said on its tile, on the next tile, on another, not said; not in
his sight and said, not.
"""
import struct
import sys

import numpy as np


def main():
    at = sys.argv[1] if len(sys.argv) > 1 else "."
    d = open(at + "/pacman.bin", "rb").read()
    n, radius, channels, sight, record, _ = struct.unpack_from("<6I", d, 8)
    recs = np.frombuffer(d, np.uint8, offset=32).reshape(n, record).astype(int)
    z = open(at + "/latents.bin", "rb").read()
    dims, frames = struct.unpack_from("<2I", z, 4)
    lat = np.frombuffer(z, np.float32, offset=12 + 3 * frames).reshape(frames, dims).astype(float)
    s = open(at + "/see.bin", "rb").read()
    count = struct.unpack_from("<I", s, 0)[0]
    side = 2 * radius + 1
    sw = np.frombuffer(s, np.float32, offset=4).reshape(count // (dims + 1), dims + 1).astype(float)
    if sw.shape[0] != 8 * side:
        sys.exit("see.bin: %d rows, not a column and a row a colour" % sw.shape[0])
    recs = recs[n - frames:]
    logit = lat @ sw[:, :dims].T + sw[:, dims]
    print("%d held-out frames, %d dimensions, his sight %d by %d" % (frames, dims, side, side))
    for kind, name in enumerate(["red", "pink", "cyan", "orange"]):
        cols = logit[:, kind * 2 * side: kind * 2 * side + side]
        rows = logit[:, kind * 2 * side + side: (kind + 1) * 2 * side]
        cx, cy = cols.argmax(1), rows.argmax(1)
        said = (cols.max(1) >= 0.0) & (rows.max(1) >= 0.0)
        gc, gr = recs[:, 4 + 2 * kind], recs[:, 5 + 2 * kind]
        dx = ((gc - recs[:, 2] + 42) % 28) - 14
        dy = gr - recs[:, 3]
        there = (gc != 255) & (abs(dx) <= radius) & (abs(dy) <= radius)
        off = abs(cx - (dx + radius)) + abs(cy - (dy + radius))
        print("%s: in his sight %d: on its tile %d, the next %d, another %d, not said %d; "
              "column right %d, row right %d; not in his sight %d: said %d" % (
                  name, there.sum(), (there & said & (off == 0)).sum(),
                  (there & said & (off == 1)).sum(), (there & said & (off > 1)).sum(),
                  (there & ~said).sum(), (there & (cx == dx + radius)).sum(),
                  (there & (cy == dy + radius)).sum(), (~there).sum(), (~there & said).sum()))


main()
