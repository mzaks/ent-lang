"""What a world model's latents (latents.bin, examples/jepa/learn_map.ent)
hold of the pellets he sees, and what the pellets do to the map, on the
held-out frames (the last of pacman.bin, which is read for their sight).

    python3 examples/jepa/check/pellets.py <a folder with pacman.bin and latents.bin>

Fit on the first half of the frames, scored on the second (as probe.py):

- the pellets in sight: their count from the latents (ridge, R^2), and
  each open tile in sight, a pellet or none, against always saying the
  commoner;
- the variance (of the frames on a tile the first half has): how much
  of the latents' the tile he stands on explains (each dimension's mean
  a tile), how much the pellets in sight on top
  of it, and the same for the slow eighth; the three leading principal
  components' share;
- the place at the latents' own scale and with every direction scaled to
  the same variance (whitened): whether the nearest frame of the first
  half is of his tile, and his column from the five nearest. What the
  second has and the first does not is there, at too small a scale for a
  distance.

Needs numpy.
"""
import struct
import sys

import numpy as np


def load(folder):
    d = open(folder + "/pacman.bin", "rb").read()
    n, radius, _, sight, record, _ = struct.unpack_from("<6I", d, 8)
    r = np.frombuffer(d, np.uint8, n * record, 32).reshape(n, record)
    lat = open(folder + "/latents.bin", "rb").read()
    dim, frames = struct.unpack_from("<2I", lat, 4)
    z = np.frombuffer(lat, "<f4", frames * dim, 12 + frames * 3)
    z = z.reshape(frames, dim).astype(np.float64)
    h = r[-frames:]
    side = 2 * radius + 1
    bits = np.unpackbits(h[:, 12:12 + sight], axis=1, bitorder="little")
    bits = bits[:, :side * side * 3].reshape(frames, side * side, 3)
    return z, h[:, 2].astype(int), h[:, 3].astype(int), bits[:, :, 0], bits[:, :, 1].astype(float)


def main():
    z, col, row, wall, pel = load(sys.argv[1])
    frames, dim = z.shape
    tr = np.arange(frames) < frames // 2
    te = ~tr
    tile = row * 28 + col
    count = pel.sum(1)

    def ridge(x, y, lam=1.0):
        xc = np.c_[x - x[tr].mean(0), np.ones(len(x))]
        w = np.linalg.solve(xc[tr].T @ xc[tr] + lam * np.eye(xc.shape[1]), xc[tr].T @ y[tr])
        return xc @ w

    def r2(y, p):
        return 1 - ((y[te] - p[te]) ** 2).sum() / ((y[te] - y[te].mean(0)) ** 2).sum()

    print("%d frames, %d dimensions; a pellet in sight in %.2f of them, %.1f on average"
          % (frames, dim, (count > 0).mean(), count.mean()))
    if count.max() > 0:
        said = ridge(z, pel) > 0.5
        open_ = (wall == 0)[te]
        there = pel[te][open_] > 0.5
        guess = said[te][open_]
        print("pellets in sight: their count R^2 %.3f; a tile's, right %.3f (always the commoner %.3f): "
              "of those with one %.3f, of those without %.3f"
              % (r2(count, ridge(z, count)), (guess == there).mean(),
                 max(there.mean(), 1 - there.mean()), guess[there].mean(), (~guess[~there]).mean()))

    by_tile = np.tile(z[tr].mean(0), (frames, 1))
    for t in np.unique(tile[tr]):
        by_tile[tile == t] = z[tr & (tile == t)].mean(0)
    rest = z - by_tile
    more = ridge(pel, rest) if count.max() > 0 else np.zeros_like(rest)
    on = te & np.isin(tile, tile[tr])
    total = ((z[on] - z[on].mean(0)) ** 2).sum(0)
    left = (rest[on] ** 2).sum(0)
    after = ((rest[on] - more[on]) ** 2).sum(0)
    slow = np.arange(dim) >= dim - dim // 8
    zc = z - z[tr].mean(0)
    _, s, vt = np.linalg.svd(zc[tr], full_matrices=False)
    share = s ** 2 / (s ** 2).sum()
    print("variance: the tile %.3f of it, the pellets in sight %.3f more; of the slow eighth's (%.2f of all) %.3f and %.3f; "
          "the three leading components %.3f"
          % (1 - left.sum() / total.sum(), (left - after).sum() / total.sum(),
             total[slow].sum() / total.sum(), 1 - left[slow].sum() / total[slow].sum(),
             (left - after)[slow].sum() / total[slow].sum(), share[:3].sum()))

    white = (zc @ vt.T) / (s / np.sqrt(tr.sum()))
    out = []
    for x in (zc, white):
        d = ((x[te][:, None, :] - x[tr][None, :, :]) ** 2).sum(2)
        five = np.argpartition(d, 5, 1)[:, :5]
        guess = col[tr][five].mean(1)
        c = col[te]
        out += [(tile[tr][d.argmin(1)] == tile[te]).mean(),
                1 - ((c - guess) ** 2).sum() / ((c - c.mean()) ** 2).sum()]
    seen = np.isin(tile[te], tile[tr]).mean()
    print("the nearest frame is of his tile: %.2f, whitened %.2f (%.2f of them on a tile of the first half); "
          "his column from five: %.2f, whitened %.2f" % (out[0], out[2], seen, out[1], out[3]))

    # With a split given: the place's dimensions and the others, each
    # alone.
    if len(sys.argv) > 2 and 0 < int(sys.argv[2]) < dim:
        place = int(sys.argv[2])
        for name, x in (("the first %d dimensions" % place, zc[:, :place]),
                        ("the other %d" % (dim - place), zc[:, place:])):
            d = ((x[te][:, None, :] - x[tr][None, :, :]) ** 2).sum(2)
            five = np.argpartition(d, 5, 1)[:, :5]
            guess = col[tr][five].mean(1)
            c = col[te]
            near = (tile[tr][d.argmin(1)] == tile[te]).mean()
            column = 1 - ((c - guess) ** 2).sum() / ((c - c.mean()) ** 2).sum()
            line = "%s alone: the nearest frame is of his tile %.2f, his column from five %.2f" % (name, near, column)
            if count.max() > 0:
                said = ridge(x, pel) > 0.5
                open_ = (wall == 0)[te]
                there = pel[te][open_] > 0.5
                line += "; a tile with a pellet said so %.3f, one without %.3f" % (
                    said[te][open_][there].mean(), (~said[te][open_][~there]).mean())
            print(line)


main()
