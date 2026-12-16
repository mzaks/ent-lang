"""The frames he came to in lives (frames.txt: a file frames.on beside a
run of learn_map.ent, predictor.mojo's predictor_frame) as pairs, and
what the predictors leave of them: the run's own, whose guess's
distance each line has, and spiking ones (spike.bin, run here as
check/spike.py runs them).

    python3 examples/jepa/check/play_pairs.py frames.txt pairs.bin [spike.bin ...] [-o play.bin]

A pair is a frame's latent, the action taken and the next frame's, both
of one life. pairs.bin (check/pairs.py, of the walk) gives the mean and
the deviations the spiking predictors were taught with. Said: the
squared error as a share of "no change", of the run's own predictor and
of each spiking one, over all pairs and apart by the hundred lives, by
the life's step, and by whether the step was into a wall. With -o the
pairs are written as pairs.bin is, the last tenth of the lives as the
test, for a predictor to be taught on them.

Needs numpy.
"""
import struct
import sys

import numpy as np

sys.argv, argv = sys.argv[:1], sys.argv[1:]
exec(open(__file__.rsplit("/", 1)[0] + "/spike.py").read().replace("\nmain()\n", "\n"))


def main():
    out = None
    if "-o" in argv:
        out = argv[argv.index("-o") + 1]
        del argv[argv.index("-o"):argv.index("-o") + 2]
    rows = np.loadtxt(argv[0])
    step, action, blocked = rows[:, 0].astype(int), rows[:, 1].astype(int), rows[:, 2] > 0
    err, still, z = rows[:, 3], rows[:, 4], (rows[:, 5:] / 100000.0).astype(np.float32)
    life = np.cumsum(step == 1) - 1
    d = open(argv[1], "rb").read()
    norm = np.frombuffer(d, "<f4", 129, 16)
    mean, dev, scale = norm[:64], norm[64:128], norm[128]
    # (a line's frame is the one after its action: the pair is the line
    # before's frame, this line's action, this line's frame)
    k = np.nonzero((step[1:] == step[:-1] + 1) & (step[1:] > 1))[0] + 1
    x = (z[k - 1] - mean) / dev
    y = (z[k] - z[k - 1]) / scale
    none = (y ** 2).sum(1) * scale * scale
    print("%d steps of %d lives, %d pairs; no change %.2f a pair, the lines' own %.2f" % (
        len(step), life.max() + 1, len(k), none.mean(), still[k].mean()))
    preds = [("the run's own", err[k])]
    for path in argv[2:]:
        m = load(path)
        e = ((run(m, x, action[k]) - y) ** 2).sum(1) * scale * scale
        preds.append((path, e))
    cuts = [("all", np.ones(len(k), bool)),
            ("first hundred lives", life[k] < 100), ("second hundred lives", life[k] >= 100),
            ("a life's steps to 50", step[k] <= 50), ("51 to 150", (step[k] > 50) & (step[k] <= 150)),
            ("151 to 300", (step[k] > 150) & (step[k] <= 300)), ("after 300", step[k] > 300),
            ("moved", ~blocked[k]), ("into a wall", blocked[k])]
    for name, e in preds:
        print(name + ":")
        for cut, on in cuts:
            if on.sum():
                print("  %-22s %6d pairs  %.4f of no change" % (cut, on.sum(), e[on].sum() / none[on].sum()))
    if out:
        lives = life.max() + 1
        test = life[k] >= lives - lives // 10
        order = np.concatenate([np.nonzero(~test)[0], np.nonzero(test)[0]])
        with open(out, "wb") as f:
            f.write(b"PACP" + struct.pack("<3I", 64, int((~test).sum()), int(test.sum())))
            f.write(norm.tobytes())
            for i in order:
                f.write(bytes([action[k[i]], 0, 0, 0]))
                f.write(x[i].astype("<f4").tobytes())
                f.write(y[i].astype("<f4").tobytes())
        print("%s: %d pairs to learn from, %d of the last lives as the test" % (out, (~test).sum(), test.sum()))


main()
