"""Probes of a world model's latents (latents.bin, examples/jepa/
learn_map.ent): whether they hold a map of the maze, by the content-
geometry paper's measures, on frames never learned from.

    python3 examples/jepa/check/probe.py latents.bin

- position R^2: a ridge readout of his column and row, fit on the first
  half of the frames and scored on the second (content);
- map R^2: the same with only the latents' two leading principal
  components, an affine map of them: whether the map is laid out in them
  without a fitted readout (the paper's map score);
- distance rho: Spearman's rank correlation of latent distance with the
  maze's shortest way, over pairs of frames at random (global geometry);
- jaggedness: the route's length in the latent over its length after a
  moving average of five frames (1 is smooth; local geometry);
- participation ratio: how many directions the latents use.

A second line splits the map by coordinate: his row and his column from
the two leading components (as map R^2), and from all the latents by
the five nearest frames of the first half (what is there however it is
laid out). A third the scale: how far the latent moves, on average, for
a step across (left or right) and for a step up or down (the frames that
follow each other, where he moved).

Needs numpy. The maze is read from pacenv.ent, next to this folder.
"""
import os
import re
import struct
import sys
from collections import deque

import numpy as np


def read(path):
    data = open(path, "rb").read()
    if data[:4] != b"PACZ":
        sys.exit("not a PACZ file")
    dim, frames = struct.unpack_from("<2I", data, 4)
    places = np.frombuffer(data, np.uint8, frames * 3, 12).reshape(frames, 3)
    z = np.frombuffer(data, "<f4", frames * dim, 12 + frames * 3)
    return z.reshape(frames, dim).astype(np.float64), places


def maze_distances():
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(here, "..", "pacenv.ent")).read()
    rows = re.findall(r'"([^"]{28})"', src)
    def open_(c, r):
        return 0 <= r <= 30 and rows[r][c % 28] not in "#-"
    tiles = [(c, r) for r in range(31) for c in range(28) if open_(c, r)]
    index = {t: i for i, t in enumerate(tiles)}
    dist = np.full((len(tiles), len(tiles)), -1, np.int32)
    for s, start in enumerate(tiles):
        dist[s, s] = 0
        q = deque([start])
        while q:
            c, r = q.popleft()
            for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = ((c + dc) % 28, r + dr)
                if open_(*n) and dist[s, index[n]] < 0:
                    dist[s, index[n]] = dist[s, index[(c, r)]] + 1
                    q.append(n)
    return index, dist


def ridge_r2(x, y, fit, test, alpha=1.0):
    mx, my = x[fit].mean(0), y[fit].mean(0)
    a, b = x[fit] - mx, y[fit] - my
    w = np.linalg.solve(a.T @ a + alpha * np.eye(a.shape[1]), a.T @ b)
    pred = (x[test] - mx) @ w + my
    resid = ((y[test] - pred) ** 2).sum(0)
    total = ((y[test] - y[test].mean(0)) ** 2).sum(0)
    return float(np.mean(1.0 - resid / total))


def nearest_r2(x, y, fit, test, k=5):
    a, b = x[fit], x[test]
    d = (b ** 2).sum(1)[:, None] - 2 * b @ a.T + (a ** 2).sum(1)[None]
    idx = np.argsort(d, 1, kind="stable")[:, :k]
    pred = y[fit][idx].mean(1)
    return float(1.0 - ((y[test] - pred) ** 2).sum() / ((y[test] - y[test].mean()) ** 2).sum())


def ranks(v):
    r = np.empty(len(v))
    r[np.argsort(v, kind="stable")] = np.arange(len(v))
    return r


def main():
    z, places = read(sys.argv[1])
    n = len(z)
    pos = places[:, :2].astype(np.float64)
    half = np.arange(n) < n // 2
    fit, test = half, ~half

    position = ridge_r2(z, pos, fit, test)

    centred = z - z.mean(0)
    eig, vec = np.linalg.eigh(np.cov(centred.T))
    order = np.argsort(eig)[::-1]
    eig, vec = eig[order], vec[:, order]
    pcs = centred @ vec[:, :2]
    map_r2 = ridge_r2(pcs, pos, fit, test, alpha=1e-6)
    pr = float(eig.sum() ** 2 / (eig ** 2).sum())

    index, dist = maze_distances()
    tile = np.array([index[(int(c), int(r))] for c, r in places[:, :2]])
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, n, 20000), rng.integers(0, n, 20000)
    latent = np.linalg.norm(z[a] - z[b], axis=1)
    way = dist[tile[a], tile[b]].astype(np.float64)
    rho = float(np.corrcoef(ranks(latent), ranks(way))[0, 1])

    kernel = np.ones(5) / 5
    smooth = np.stack([np.convolve(z[:, k], kernel, "valid") for k in range(z.shape[1])], 1)
    jag = float(np.linalg.norm(np.diff(z, axis=0), axis=1).sum()
                / np.linalg.norm(np.diff(smooth, axis=0), axis=1).sum())

    print("%d frames, %d dimensions: position R^2 %.3f, map R^2 %.3f, distance rho %.3f, "
          "jaggedness %.2f, participation ratio %.1f"
          % (n, z.shape[1], position, map_r2, rho, jag, pr))
    print("map R^2 of his row %.3f, of his column %.3f; nearest frames: row %.3f, column %.3f"
          % (ridge_r2(pcs, pos[:, 1:], fit, test, alpha=1e-6),
             ridge_r2(pcs, pos[:, :1], fit, test, alpha=1e-6),
             nearest_r2(z, pos[:, 1], fit, test), nearest_r2(z, pos[:, 0], fit, test)))

    step = np.linalg.norm(np.diff(z, axis=0), axis=1)
    moved = np.diff(pos, axis=0)
    across = (np.abs(moved[:, 0]) > 0) & (moved[:, 1] == 0) & (np.abs(moved[:, 0]) < 2)
    upright = (moved[:, 0] == 0) & (np.abs(moved[:, 1]) == 1)
    print("a step across moves the latent %.3f, a step up or down %.3f"
          % (step[across].mean(), step[upright].mean()))


main()
