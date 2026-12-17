"""The frames of a recording as pairs for a predictor trained by itself
(examples/jepa/spike_predict.ent): the trained spiking encoder's latent
of a frame, the action taken, and the latent of the frame after.

    python3 examples/jepa/check/pairs.py <folder> <encoder.bin> [pairs.bin]

<folder> has pacman.bin (explore.ent) and, of the run whose encoder it
is, latents.bin and guesses.bin (learn_map.ent); <encoder.bin> is that
run's encoder as examples/jepa/talk has it (the first 298816 numbers of
model.bin after its 12 bytes). The latents of all the frames are made
here as enc_bench.c makes them (8 steps from rest, the readouts' mean)
and held against latents.bin's, which has the held-out frames alone.

A pair is left out where the frame after begins an episode. The last
5000 frames (the held-out ones of the run) are the test. Written, with
"PACP", the dimensions, the training pairs and the test pairs (u32
each); the training frames' mean, a dimension each, their deviation,
and the changes' deviation (f32: what a predictor's answer is turned
back into a latent with); then a pair the action (a byte), whether it does not
follow the pair before it in the file (a byte: for a predictor that
carries a state from frame to frame) and two bytes of nought, the latent less
the training frames' mean over their deviation, a dimension each, and
the change to the next latent over the deviation of all the changes
(one number, so an error as a share of the changes' size is the same
in either measure), f32.

Said too, on the test pairs, the squared error as a share of that of
saying "no change": of a straight-line fit of the change from the
latent and the action, of one such fit an action, and of the run's own
predictor (guesses.bin: it has a carried state, these have not).

Needs numpy.
"""
import struct
import sys

import numpy as np

IN, H, Z, STRIDE, STEPS = 847, 256, 64, 1103, 8


def latents(w, bits):
    win = w[:H * STRIDE].reshape(H, STRIDE)[:, :IN]
    wrec = w[:H * STRIDE].reshape(H, STRIDE)[:, IN:IN + H]
    out = w[H * STRIDE:H * STRIDE + Z * H].reshape(Z, H)
    bias = w[H * STRIDE + Z * H:H * STRIDE + Z * H + Z]
    n = bits.shape[0]
    z = np.zeros((n, Z), np.float32)
    for a in range(0, n, 4096):
        x = bits[a:a + 4096].astype(np.float32)
        drive = x @ win.T
        v = np.zeros_like(drive)
        f = np.zeros_like(drive)
        y = np.zeros((x.shape[0], Z), np.float32)
        vote = np.zeros_like(y)
        for _ in range(STEPS):
            v = np.float32(0.9) * v + drive + f @ wrec.T
            f = (v >= 1.0).astype(np.float32)
            v = v - f
            y = np.float32(0.9) * y + bias + f @ out.T
            vote += y
        z[a:a + 4096] = vote / STEPS
    return z


def fit(x, y, lam=1e-3):
    x1 = np.hstack([x, np.ones((x.shape[0], 1))])
    return np.linalg.solve(x1.T @ x1 + lam * np.eye(x1.shape[1]), x1.T @ y)


def said(w, x):
    return np.hstack([x, np.ones((x.shape[0], 1))]) @ w


def main():
    folder, enc = sys.argv[1], sys.argv[2]
    d = open(folder + "/pacman.bin", "rb").read()
    n, radius, channels, sight, record, _ = struct.unpack_from("<6I", d, 8)
    r = np.frombuffer(d, np.uint8, n * record, 32).reshape(n, record)
    bits = np.unpackbits(r[:, 12:12 + sight], axis=1, bitorder="little")[:, :IN]
    w = np.fromfile(enc, "<f4")
    z = latents(w, bits)
    lat = open(folder + "/latents.bin", "rb").read()
    dim, frames = struct.unpack_from("<2I", lat, 4)
    held = np.frombuffer(lat, "<f4", frames * dim, 12 + frames * 3).reshape(frames, dim)
    apart = np.abs(z[-frames:] - held).max(1)
    off = int((apart > 1e-3).sum())
    print("latents of %d frames; the %d held-out ones against latents.bin: %.2g apart at the most in all but %d (a neuron at its threshold, the sums in another order)" % (
        n, frames, apart[apart <= 1e-3].max(), off))
    if off > frames // 500:
        sys.exit("not the run's encoder")

    action = r[:, 0].astype(int) & 3
    start = (r[:, 1] & 1) > 0
    ok = ~start[1:]
    at = np.nonzero(ok)[0]
    tr = at[at < n - frames - 1]
    te = at[at >= n - frames]
    mean, dev = z[tr].mean(0), z[tr].std(0)
    x = (z - mean) / dev
    change = z[1:] - z[:-1]
    scale = change[tr].std()
    y = change / scale
    print("%d training pairs, %d test pairs; a latent's length %.2f, a change's %.2f" % (
        len(tr), len(te), np.linalg.norm(z[tr], axis=1).mean(), np.linalg.norm(change[tr], axis=1).mean()))

    def share(e, t):
        """The squared error e of the test pairs against the changes t: of
        all the dimensions, of the first 16 (the place), of the rest."""
        return "%.4f of no change (place %.4f, the rest %.4f)" % (
            (e ** 2).sum() / (t ** 2).sum(), (e[:, :16] ** 2).sum() / (t[:, :16] ** 2).sum(),
            (e[:, 16:] ** 2).sum() / (t[:, 16:] ** 2).sum())

    hot = np.eye(4)[action]
    one = fit(np.hstack([x[tr], hot[tr]]), y[tr])
    print("a straight-line fit: " + share(said(one, np.hstack([x[te], hot[te]])) - y[te], y[te]))
    e = np.zeros_like(y[te])
    for a in range(4):
        m = tr[action[tr] == a]
        e[action[te] == a] = said(fit(x[m], y[m]), x[te[action[te] == a]]) - y[te[action[te] == a]]
    print("a straight-line fit an action: " + share(e, y[te]))
    try:
        raw = open(folder + "/guesses.bin", "rb").read()
        g = np.frombuffer(raw, "<f4", frames * 4 * dim, 12).reshape(frames, 4, dim)
        k = te - (n - frames)
        print("the run's predictor (guesses.bin): " + share(g[k, action[te]] - z[te + 1], z[te + 1] - z[te]))
    except FileNotFoundError:
        pass

    if len(sys.argv) > 3:
        with open(sys.argv[3], "wb") as f:
            f.write(b"PACP" + struct.pack("<3I", Z, len(tr), len(te)))
            f.write(mean.astype("<f4").tobytes() + dev.astype("<f4").tobytes())
            f.write(struct.pack("<f", scale))
            every = np.concatenate([tr, te])
            # (a pair that does not follow the one before it in the file:
            # the first, one after an episode's beginning, the test's first)
            fresh = np.ones(len(every), bool)
            fresh[1:] = every[1:] != every[:-1] + 1
            fresh[len(tr)] = True
            for k, new in zip(every, fresh):
                f.write(bytes([action[k], int(new), 0, 0]))
                f.write(x[k].astype("<f4").tobytes())
                f.write(y[k].astype("<f4").tobytes())
        print("%s: %d pairs of %d bytes" % (sys.argv[3], len(tr) + len(te), 4 + 8 * Z))


main()
