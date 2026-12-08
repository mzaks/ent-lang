"""What a world model holds of what lies ahead, on the held-out frames:
the pellets ahead of a frame (each step later 0.9 of one now) and being
caught ahead (0.9 a step), as the walk went on (encoder.ent's Told),
read from latents.bin (and states.bin) of examples/jepa/learn_map.ent.

    python3 examples/jepa/check/ahead.py <folder>

Fit on the first half of the frames, scored on the second: the share of
the variance explained (R2). A linear readout an action (ridge); the
same of 512 random features of the input (a ReLU each: what a small
network could read); each from the latent, from the latent with the
carried state, and from the frame's own sight (what there is to have
without memory).

Needs numpy.
"""
import os
import struct
import sys

import numpy as np


def main(folder):
    d = open(folder + "/pacman.bin", "rb").read()
    n, radius, channels, sight, record, _ = struct.unpack_from("<6I", d, 8)
    r = np.frombuffer(d, np.uint8, n * record, 32).reshape(n, record)
    flags = r[:, 1].astype(int)
    ate = ((flags >> 2) | (flags >> 3)) & 1
    caught = (flags >> 4) & 1
    over = (flags & 112) != 0
    eats = np.zeros(n)
    dies = np.zeros(n)
    e = c = 0.0
    for i in range(n - 1, -1, -1):
        if over[i]:
            e = c = 0.0
        e = ate[i] + 0.9 * e
        c = caught[i] + 0.9 * c
        eats[i] = e
        dies[i] = c
    lat = open(folder + "/latents.bin", "rb").read()
    dim, frames = struct.unpack_from("<2I", lat, 4)
    z = np.frombuffer(lat, "<f4", frames * dim, 12 + frames * 3).reshape(frames, dim).astype(float)
    h = r[-frames:]
    act = h[:, 0].astype(int) & 3
    side = 2 * radius + 1
    bits = np.unpackbits(h[:, 12:12 + sight], axis=1, bitorder="little")[:, :side * side * channels].astype(float)
    ins = {"latent": z, "sight": bits}
    s = folder + "/states.bin"
    if os.path.exists(s):
        raw = open(s, "rb").read()
        units = struct.unpack_from("<I", raw, 4)[0]
        st = np.frombuffer(raw, "<f4", frames * units, 12).reshape(frames, units).astype(float)
        ins["latent and state"] = np.hstack([z, st])
    ys = {"pellets ahead": eats[-frames:], "caught ahead": dies[-frames:]}
    half = frames // 2
    rng = np.random.default_rng(1)

    def score(x, y, lam):
        x = (x - x[:half].mean(0)) / (x[:half].std(0) + 1e-6)
        pred = np.zeros(frames)
        for a in range(4):
            m = act == a
            xa = np.hstack([x[m], np.ones((m.sum(), 1))])
            tr = np.arange(frames)[m] < half
            w = np.linalg.solve(xa[tr].T @ xa[tr] + lam * np.eye(xa.shape[1]), xa[tr].T @ y[m][tr])
            pred[m] = xa @ w
        t = y[half:]
        return 1.0 - ((pred[half:] - t) ** 2).sum() / ((t - t.mean()) ** 2).sum()

    for name, y in ys.items():
        print(f"{name} (mean {y.mean():.3f}, deviation {y.std():.3f}):")
        for kind, x in ins.items():
            xs = (x - x[:half].mean(0)) / (x[:half].std(0) + 1e-6)
            proj = rng.normal(size=(x.shape[1], 512)) / np.sqrt(x.shape[1])
            feats = np.maximum(xs @ proj + rng.normal(size=512), 0.0)
            lin = max(score(x, y, lam) for lam in (1.0, 10.0, 100.0))
            non = max(score(feats, y, lam) for lam in (1.0, 10.0, 100.0))
            print(f"  from the {kind}: linear {lin:.3f}, random features {non:.3f}")


main(sys.argv[1])
