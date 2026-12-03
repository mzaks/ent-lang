"""What a world model remembers of the pellets, on the held-out frames (the
last of pacman.bin, read for their sight and for the pellets left in the
whole maze): from latents.bin, guesses.bin and, where the predictor has a
carried state, states.bin (examples/jepa/learn_map.ent).

    python3 examples/jepa/check/memory.py <folder> [window]

Fit on the first half of the frames, scored on the second.

1. A tile coming into sight (he moved, and the tile was not in the frame
   before): a pellet on it or none. A linear readout of the pellets in
   sight is fitted on the frames' own latents, then asked of the guess
   of the next frame (the action taken's). Against the same readout of
   the frame's own latent when it is there (what the latent holds at
   all), and of the latent before the step (no memory, no guess).

2. A tile out of sight that had a pellet when the episode began: is it
   still there (he has not stood on it since). Read linearly from the
   carried state; against the same from the frame's latent alone, from
   the last `window` latents side by side (3 unless given), from how
   many steps the episode has gone, and against always saying the
   commoner of each tile. Balanced: the mean of how often an eaten one
   is said eaten and one still there said there.

Needs numpy.
"""
import os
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
    bits = bits[:, :side * side * 3].reshape(frames, side, side, 3)
    left = np.unpackbits(h[:, 12 + sight:12 + sight + 109], axis=1, bitorder="little")[:, :868]
    out = {"z": z, "radius": radius, "action": h[:, 0].astype(int),
           "start": (h[:, 1] & 1) > 0, "blocked": (h[:, 1] & 2) > 0,
           "col": h[:, 2].astype(int), "row": h[:, 3].astype(int),
           "wall": bits[..., 0] > 0, "pel": bits[..., 1].astype(float),
           "left": left.astype(float)}
    g = folder + "/guesses.bin"
    if os.path.exists(g):
        raw = open(g, "rb").read()
        out["guess"] = np.frombuffer(raw, "<f4", frames * 4 * dim, 12).reshape(
            frames, 4, dim).astype(np.float64)
    s = folder + "/states.bin"
    if os.path.exists(s):
        raw = open(s, "rb").read()
        units, count = struct.unpack_from("<2I", raw, 4)
        out["state"] = np.frombuffer(raw, "<f4", count * units, 12).reshape(
            count, units).astype(np.float64)
    return out


def ridge(x, y, tr, lam=1.0):
    mean = x[tr].mean(0)
    xc = np.c_[x - mean, np.ones(len(x))]
    w = np.linalg.solve(xc[tr].T @ xc[tr] + lam * np.eye(xc.shape[1]), xc[tr].T @ y[tr])
    return lambda q: np.c_[q - mean, np.ones(len(q))] @ w


def balanced(said, truth):
    yes = said[truth].mean() if truth.any() else float("nan")
    no = (~said[~truth]).mean() if (~truth).any() else float("nan")
    return (yes + no) / 2, yes, no


def main():
    folder = sys.argv[1]
    window = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    m = load(folder)
    z = m["z"]
    frames, dim = z.shape
    radius = m["radius"]
    side = 2 * radius + 1
    tr = np.arange(frames) < frames // 2
    te = ~tr

    # 1. Tiles coming into sight.
    if "guess" in m:
        pel = m["pel"].reshape(frames, side * side)
        read = ridge(z, pel, tr)
        nxt = np.arange(frames - 1)
        ok = ~m["start"][nxt + 1] & ~m["blocked"][nxt]
        dc = (m["col"][nxt + 1] - m["col"][nxt] + 14) % 28 - 14
        dr = m["row"][nxt + 1] - m["row"][nxt]
        ys, xs = np.mgrid[-radius:radius + 1, -radius:radius + 1]
        # (a tile of the next frame, as the frame before had it)
        new = (np.abs(xs[None] + dc[:, None, None]) > radius) | \
              (np.abs(ys[None] + dr[:, None, None]) > radius)
        new &= ~m["wall"][nxt + 1] & ok[:, None, None] & te[nxt + 1][:, None, None]
        new = new.reshape(len(nxt), side * side)
        truth = pel[nxt + 1][new] > 0.5
        taken = m["guess"][nxt, m["action"][nxt]]
        err = ((taken - z[nxt + 1]) ** 2).sum(1)
        still = ((z[nxt] - z[nxt + 1]) ** 2).sum(1)
        use = ok & te[nxt + 1]
        print("%d frames; a step guessed %.4f from the frame (no change %.4f) on the %d moves scored"
              % (frames, err[use].mean(), still[use].mean(), use.sum()))
        print("tiles coming into sight: %d, a pellet on %.3f of them" % (truth.size, truth.mean()))
        for name, x in (("the guess of the frame", taken), ("the frame's own latent", z[nxt + 1]),
                        ("the latent before the step", z[nxt])):
            said = read(x)[new] > 0.5
            b, yes, no = balanced(said, truth)
            print("  read from %-27s balanced %.3f (a pellet said so %.3f, none said so %.3f)"
                  % (name + ":", b, yes, no))

    # 2. Pellets out of sight.
    left = m["left"]
    episode = np.cumsum(m["start"])
    since = np.zeros(frames)
    for i in range(1, frames):
        since[i] = 0 if m["start"][i] else since[i - 1] + 1
    had = left.max(0) > 0
    tiles = np.flatnonzero(had)
    tcol = tiles % 28
    trow = tiles // 28
    dcol = np.abs((tcol[None] - m["col"][:, None] + 14) % 28 - 14)
    drow = np.abs(trow[None] - m["row"][:, None])
    hidden = (dcol > radius) | (drow > radius)
    y = left[:, tiles]
    truth = (y > 0.5)[te][hidden[te]]
    print("pellets out of sight: %d tiles that had one, %.1f of them out of sight a frame, a pellet still on %.3f of those"
          % (len(tiles), hidden.mean(1).mean() * len(tiles), truth.mean()))
    commoner = (y[tr].mean(0) > 0.5)[None].repeat(frames, 0)
    b, yes, no = balanced(commoner[te][hidden[te]], truth)
    print("  %-34s balanced %.3f (still there said so %.3f, eaten said so %.3f)"
          % ("always the commoner of the tile:", b, yes, no))
    wide = np.zeros((frames, window * dim))
    for k in range(window):
        wide[k:, k * dim:(k + 1) * dim] = z[:frames - k]
        for i in range(frames):
            if since[i] < k:
                wide[i, k * dim:(k + 1) * dim] = 0.0
    feats = [("the steps the episode has gone:", np.c_[since / 1000.0, (since / 1000.0) ** 2]),
             ("the frame's latent:", z), ("the last %d latents:" % window, wide)]
    if "state" in m:
        feats.append(("the carried state:", m["state"]))
        feats.append(("the state and the latent:", np.c_[m["state"], z]))
    for name, x in feats:
        said = ridge(x, y, tr)(x) > 0.5
        b, yes, no = balanced(said[te][hidden[te]], truth)
        print("  read from %-24s balanced %.3f (still there said so %.3f, eaten said so %.3f)"
              % (name, b, yes, no))
    _ = episode


main()
