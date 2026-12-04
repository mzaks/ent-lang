"""What a world model holds of the ghosts, on the held-out frames (the
last of pacman.bin, read for their sight): from latents.bin and
guesses.bin (examples/jepa/learn_map.ent).

    python3 examples/jepa/check/ghosts.py <folder> [place]

Fit on the first half of the frames, scored on the second. A tile of
his sight has a ghost or none (the tile's third channel); a linear
readout of every tile is fitted on the frames' own latents. Balanced:
the mean of how often a ghost is said where one is and none where none
is, over the tiles that are no wall.

1. Now: the readout of the frame's own latent; with `place`, of the
   latent's first so many dimensions alone and of the others alone.

2. Next: where the ghosts are in the next frame (no episode beginning
   between), read by the same readout from the guess of that frame (the
   action taken's); against the next frame's own latent (what there is
   to have), the latent before the step (a ghost that stood still, as
   he sees it), and saying of the next frame what is in this one, moved
   by his own step (no ghost moved). Of the tiles where a ghost is in
   the next frame, apart those where none was in this (as he will see
   them): a ghost come there.

Needs numpy.
"""
import os
import struct
import sys

import numpy as np


def load(folder):
    d = open(folder + "/pacman.bin", "rb").read()
    n, radius, channels, sight, record, _ = struct.unpack_from("<6I", d, 8)
    r = np.frombuffer(d, np.uint8, n * record, 32).reshape(n, record)
    lat = open(folder + "/latents.bin", "rb").read()
    dim, frames = struct.unpack_from("<2I", lat, 4)
    z = np.frombuffer(lat, "<f4", frames * dim, 12 + frames * 3)
    z = z.reshape(frames, dim).astype(np.float64)
    h = r[-frames:]
    side = 2 * radius + 1
    bits = np.unpackbits(h[:, 12:12 + sight], axis=1, bitorder="little")
    bits = bits[:, :side * side * channels].reshape(frames, side, side, channels)
    out = {"z": z, "radius": radius, "action": h[:, 0].astype(int) & 3,
           "start": (h[:, 1] & 1) > 0, "blocked": (h[:, 1] & 2) > 0,
           "col": h[:, 2].astype(int), "row": h[:, 3].astype(int),
           "wall": bits[..., 0] > 0, "ghost": bits[..., 2].astype(float)}
    g = folder + "/guesses.bin"
    if os.path.exists(g):
        raw = open(g, "rb").read()
        out["guess"] = np.frombuffer(raw, "<f4", frames * 4 * dim, 12).reshape(
            frames, 4, dim).astype(np.float64)
    return out


def ridge(x, y, tr, lam=1.0):
    """A readout a column of y, the frames with it counting as much in
    all as those without (a ghost is on few tiles)."""
    mean = x[tr].mean(0)
    xc = np.c_[x - mean, np.ones(len(x))]
    a = xc[tr]
    if y.ndim == 1:
        y = y[:, None]
    w = np.zeros((xc.shape[1], y.shape[1]))
    for t in range(y.shape[1]):
        yt = y[tr, t]
        on = yt.sum()
        if on == 0:
            w[-1, t] = -1.0
            continue
        each = np.where(yt > 0.5, (len(yt) - on) / on, 1.0)
        w[:, t] = np.linalg.solve((a * each[:, None]).T @ a + lam * np.eye(a.shape[1]),
                                  (a * each[:, None]).T @ yt)
    if w.shape[1] == 1:
        return lambda q: (np.c_[q - mean, np.ones(len(q))] @ w)[:, 0]
    return lambda q: np.c_[q - mean, np.ones(len(q))] @ w


def balanced(said, truth):
    yes = said[truth].mean() if truth.any() else float("nan")
    no = (~said[~truth]).mean() if (~truth).any() else float("nan")
    return (yes + no) / 2, yes, no


def main():
    m = load(sys.argv[1])
    place = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    z = m["z"]
    frames, dim = z.shape
    radius = m["radius"]
    side = 2 * radius + 1
    tiles = side * side
    tr = np.arange(frames) < frames // 2
    te = ~tr
    ghost = m["ghost"].reshape(frames, tiles)
    open_ = ~m["wall"].reshape(frames, tiles)
    count = ghost.sum(1)
    print("%d frames, %d dimensions; a ghost in sight in %.3f of them, %.2f on average; episodes begin at %.4f of the frames"
          % (frames, dim, (count > 0).mean(), count.mean(), m["start"].mean()))
    if count.max() == 0:
        print("no ghosts in this walk")
        return

    # 1. Now.
    parts = [("the latent:", z)]
    if 0 < place < dim:
        parts += [("its first %d dimensions:" % place, z[:, :place]),
                  ("the other %d:" % (dim - place), z[:, place:])]
    truth = (ghost > 0.5)[te][open_[te]]
    for name, x in parts:
        said = (ridge(x, ghost, tr)(x) > 0.5)[te][open_[te]]
        b, yes, no = balanced(said, truth)
        seen = ridge(x, (count > 0).astype(float), tr)(x) > 0.5
        bs, _, _ = balanced(seen[te], (count > 0)[te])
        print("now, read from %-26s a tile's ghost balanced %.3f (a ghost said so %.3f, none said so %.3f); a ghost in sight at all %.3f"
              % (name, b, yes, no, bs))

    # 2. Next.
    if "guess" not in m:
        return
    read = ridge(z, ghost, tr)
    nxt = np.arange(frames - 1)
    ok = ~m["start"][nxt + 1] & te[nxt + 1]
    taken = m["guess"][nxt, m["action"][nxt]]
    # (this frame's ghosts as the next frame would have them had none moved)
    dc = (m["col"][nxt + 1] - m["col"][nxt] + 14) % 28 - 14
    dr = m["row"][nxt + 1] - m["row"][nxt]
    grid = m["ghost"]
    still = np.zeros((frames - 1, side, side))
    for i in np.flatnonzero(ok):
        g = grid[i]
        y0, x0 = max(0, dr[i]), max(0, dc[i])
        y1, x1 = side + min(0, dr[i]), side + min(0, dc[i])
        if y1 > y0 and x1 > x0:
            still[i, y0 - dr[i]:y1 - dr[i], x0 - dc[i]:x1 - dc[i]] = g[y0:y1, x0:x1]
    still = still.reshape(frames - 1, tiles) > 0.5
    there = (ghost[nxt + 1] > 0.5)
    mask = ok[:, None] & open_[nxt + 1]
    come = mask & there & ~still
    truth = there[mask]
    print("next: %d frames; a ghost on %.4f of the open tiles, %.3f of those not where one was"
          % (ok.sum(), truth.mean(), come.sum() / max((mask & there).sum(), 1)))
    for name, x in (("the guess of the frame:", taken), ("the next frame's own latent:", z[nxt + 1]),
                    ("the latent before the step:", z[nxt])):
        said = read(x) > 0.5
        b, yes, no = balanced(said[mask], truth)
        print("  read from %-29s balanced %.3f (a ghost said so %.3f, none said so %.3f); of the ghosts come to a tile %.3f"
              % (name, b, yes, no, said[come].mean() if come.any() else float("nan")))
    b, yes, no = balanced(still[mask], truth)
    print("  %-39s balanced %.3f (a ghost said so %.3f, none said so %.3f)"
          % ("as if no ghost moved:", b, yes, no))


main()
