"""The spiking predictor of spike.bin (examples/jepa/spike_data.ent's
`keep`) run here on the test pairs of pairs.bin (check/pairs.py), as
predictor.mojo's spike_guess runs it: the error it leaves as a share of
"no change" is to be the last test line of the run that wrote it, and
the sum printed last what predictor_spike says when it takes the file.

    python3 examples/jepa/check/spike.py spike.bin pairs.bin

Needs numpy.
"""
import struct
import sys

import numpy as np


def load(path):
    d = open(path, "rb").read()
    h, steps = struct.unpack_from("<2I", d, 4)
    w = np.frombuffer(d, "<f4", offset=12)
    # (64 readouts, or 256: 64 an action)
    r = (len(w) - 129 - h * 68 - h * h) // (h + 1)
    at = [0, 64, 128, 129, 129 + h * 68, 129 + h * 68 + h * h, 129 + h * 68 + h * h + r * h]
    return {"h": h, "steps": steps, "carry": d[3:4] == b"T", "mean": w[at[0]:at[1]], "dev": w[at[1]:at[2]], "scale": w[at[2]],
            "win": w[at[3]:at[4]].reshape(h, 68), "rec": w[at[4]:at[5]].reshape(h, h),
            "out": w[at[5]:at[6]].reshape(r, h), "bias": w[at[6]:at[6] + r]}


def run_on(m, x, action, fresh):
    """With a carried state: the pairs one after another, the hidden
    neurons' potentials and last spikes going on from a pair to the next
    unless it is `fresh`, the readouts from nought each."""
    h = m["h"]
    out = np.zeros((len(x), 64), np.float32)
    v = np.zeros(h, np.float32)
    f = np.zeros(h, np.float32)
    rec, wout, bias = m["rec"], m["out"], m["bias"]
    for i in range(len(x)):
        if fresh[i]:
            v[:] = 0
            f[:] = 0
        drive = m["win"][:, :64] @ x[i] + m["win"][:, 64 + action[i]]
        y = np.zeros(len(bias), np.float32)
        for _ in range(m["steps"]):
            v = np.float32(0.9) * v + drive + rec @ f
            f = (v >= 1.0).astype(np.float32)
            v = v - f
            y = np.float32(0.9) * y + wout @ f + bias
        out[i] = y.reshape(4, 64)[action[i]] if len(y) == 256 else y
    return out


def run(m, x, action):
    """x: the latents less the mean over the deviation; the readouts
    after the last step (the change over the changes' deviation)."""
    n = x.shape[0]
    drive = x @ m["win"][:, :64].T + m["win"][:, 64 + action].T
    v = np.zeros((n, m["h"]), np.float32)
    f = np.zeros_like(v)
    y = np.zeros((n, len(m["bias"])), np.float32)
    for _ in range(m["steps"]):
        v = np.float32(0.9) * v + drive + f @ m["rec"].T
        f = (v >= 1.0).astype(np.float32)
        v = v - f
        y = np.float32(0.9) * y + f @ m["out"].T + m["bias"]
    if y.shape[1] == 256:
        y = y.reshape(n, 4, 64)[np.arange(n), action]
    return y


def main():
    m = load(sys.argv[1])
    d = open(sys.argv[2], "rb").read()
    dim, train, test = struct.unpack_from("<3I", d, 4)
    r = np.frombuffer(d, np.uint8, (train + test) * 516, 16 + 516).reshape(train + test, 516)[train:]
    action = r[:, 0].astype(int)
    x = r[:, 4:4 + 256].copy().view("<f4")
    want = r[:, 260:516].copy().view("<f4")
    y = run_on(m, x, action, r[:, 1] > 0) if m["carry"] else run(m, x, action)
    e, t = y - want, want
    print("%d test pairs: %.6f of no change (place %.6f, the rest %.6f)" % (
        test, (e ** 2).sum() / (t ** 2).sum(), (e[:, :16] ** 2).sum() / (t[:, :16] ** 2).sum(),
        (e[:, 16:] ** 2).sum() / (t[:, 16:] ** 2).sum()))
    still = run(m, np.zeros((1, 64), np.float32), np.array([0]))
    print("from the mean latent, action 0: the answers' sizes sum to %.6f" % np.abs(still).sum())


main()
