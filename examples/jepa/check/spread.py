#!/usr/bin/env python3
"""The spiking encoder's weights with the spread of analog cells.

  python3 spread.py in/model.bin out/model.bin way sigma draw
  python3 spread.py in/model.bin pacman.bin        (how far the latents move, all ways)

way rel:  every weight times 1 + sigma * N(0, 1): a cell pair of which one
          cell is off, the other's conductance off by a share of itself.
way full: every weight there is plus sigma * its row's greatest size * N(0, 1):
          an error of a share of the full range, as of writing or reading.
A drawn error stays for the run (spread, not noise from read to read).
Synapses that are not there (weight 0) stay so, the biases are not touched,
the predictor and the heads are as trained. Weights only: neurons ideal.
"""
import sys
import numpy as np
IN, H, Z, STEPS, SIZE = 847, 256, 64, 8, 298816
ROW = IN + H

def spread(w, way, sigma, draw):
    rng = np.random.default_rng(draw)
    w = w.astype(np.float64).copy()
    for a, n, m in ((0, H, ROW), (H * ROW, Z, H)):
        r = w[a:a + n * m].reshape(n, m)
        e = rng.standard_normal(r.shape) * sigma
        r += r * e if way == "rel" else np.where(r != 0, e * np.abs(r).max(1, keepdims=True), 0)
    return w.astype(np.float32)

def encode(w, x):
    hid = w[:H * ROW].reshape(H, ROW); out = w[H * ROW:H * ROW + Z * H].reshape(Z, H); bias = w[H * ROW + Z * H:]
    drive = x @ hid[:, :IN].T
    v = np.zeros((len(x), H), np.float32); s = np.zeros_like(v); y = np.zeros((len(x), Z), np.float32); vote = np.zeros_like(y)
    for _ in range(STEPS):
        v = 0.9 * v + drive + s @ hid[:, IN:].T
        s = (v >= 1).astype(np.float32); v -= s
        y = 0.9 * y + s @ out.T + bias; vote += y
    return vote / STEPS

def main():
    d = open(sys.argv[1], "rb").read()
    assert d[:4] == b"ENTM" and np.frombuffer(d, np.uint32, 1, 4)[0] == SIZE
    w = np.frombuffer(d, np.float32, SIZE, 12)
    if len(sys.argv) > 3:
        way, sigma, draw = sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
        new = spread(w, way, sigma, draw) if sigma else w
        open(sys.argv[2], "wb").write(d[:12] + new.tobytes() + d[12 + SIZE * 4:])
        return
    f = open(sys.argv[2], "rb").read(); head = np.frombuffer(f, np.uint32, 8); rec = int(head[6])
    all_ = np.frombuffer(f, np.uint8, int(head[2]) * rec, 32).reshape(-1, rec)[::25]
    x = np.unpackbits(all_[:, 12:12 + (IN + 7) // 8], axis=1, bitorder="little")[:, :IN].astype(np.float32)
    z = encode(w, x); centred = z - z.mean(0)
    print(f"{len(x)} views; a latent's length {np.linalg.norm(z,axis=1).mean():.2f}, from the mean {np.linalg.norm(centred,axis=1).mean():.2f}")
    for way in ("rel", "full"):
        for sigma in (0.01, 0.02, 0.05, 0.1, 0.2, 0.3):
            m = [np.linalg.norm(encode(spread(w, way, sigma, k), x) - z, axis=1).mean() for k in (1, 2, 3)]
            print(f"{way:4} {sigma:.2f} moves by " + " ".join(f"{a:6.2f}" for a in m))
main()
