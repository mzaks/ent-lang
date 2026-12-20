"""A first learned belief, in numpy: can a small network that sees what
the car sees say what is round it better than believe.ent's grid does,
where the grid is wrong (what moves, plain faces, what the body hides)?
A trial of the idea before anything is built in ent; nothing here is
fast or final.

  python3 belief.py train.bin test.bin [epochs [hidden [seed]]]

The network, once a record (0.2 s):

  u = relu(W1 x)                     x: the rays (hit, range, kerb, off),
                                     the grid along the 360 rays (has,
                                     range), how the car believes it
                                     moved since the record before, its
                                     speed and wheel, which vehicle
  h = GRU(h, u)                      the belief: what is carried
  now:   head(h)        -> along each of the 360 rays, whether something
                           is within 15 m and how far: as a change to
                           what the grid says there (a network that
                           has learned nothing says what the grid says)
  ahead: c = tanh(P [h, move])       the belief k records on, guessed from
                                     how the car will have moved by then
         head(c)        -> the same, k records on, as a change to the
                           grid of now seen from there (a still world)
         and c is pulled to the h the network has k records on, which
         is not changed by that (the JEPA part: a guess in the latent,
         with its target held still)

It learns from the truth along the rays (record.ent), which a car has
not; the guess in the latent needs none. Gradients are written out by
hand (`check` holds them against differences).
"""
import sys
import time
import numpy as np
import data

AHEAD = (5, 10)
T = 40
SCALE = 15.0


def features(d, i):
    """What the network is given at the records i."""
    sight = d["ray_sight"][i]
    hit = sight >= 5
    off = sight == 0
    rng = np.clip(d["ray_range"][i] / SCALE, 0, 1)
    g = d["grid"][i]
    has = np.isfinite(g)
    c = d["cams"][i]
    sees = np.isfinite(c)
    return np.concatenate([hit, np.where(off, 0, rng), sight == 5, off, has, np.where(has, g / SCALE, 1.0),
                           sees, np.where(sees, c / SCALE, 1.0),
                           d["moved"][i] * np.array([2.0, 2.0, 5.0], np.float32), d["motion"][i],
                           np.eye(3, dtype=np.float32)[d["kind"][i]]], axis=1).astype(np.float32)


def prepare(d):
    """How the car believes it moved from the record before to each (in
    its frame of before), and the middle of the body as believed."""
    b = d["believed"]
    dx, dy = np.diff(b[:, 0], prepend=b[0, 0]), np.diff(b[:, 1], prepend=b[0, 1])
    hp = np.r_[b[0, 2], b[:-1, 2]]
    dh = np.angle(np.exp(1j * (b[:, 2] - hp)))
    moved = np.stack([dx * np.cos(hp) + dy * np.sin(hp), dy * np.cos(hp) - dx * np.sin(hp), dh], 1)
    moved[d["start"]] = 0
    d["moved"] = moved.astype(np.float32)
    mid = data.MIDDLE[d["kind"]]
    d["mid"] = np.stack([b[:, 0] + mid * np.cos(b[:, 2]), b[:, 1] + mid * np.sin(b[:, 2]), b[:, 2]], 1)
    # What the cameras have now along the 360, and the nearer of that and
    # the grid: what is known, which the network's word is a change to.
    d["cams"] = mm(data.cameras_now(d))
    d["known"] = np.minimum(d["grid"], d["cams"])
    p = d["pose"]
    d["true_mid"] = np.stack([p[:, 0] + mid * np.cos(p[:, 2]), p[:, 1] + mid * np.sin(p[:, 2]), p[:, 2]], 1)


def mm(r):
    """To the millimetre, as belief.mojo keeps it (u16); inf stays."""
    fin = np.isfinite(r)
    q = np.minimum(np.floor(np.where(fin, r, 0).astype(np.float64) * 1000 + 0.5), 65534)
    return np.where(fin, q.astype(np.float32) * np.float32(0.001), np.inf).astype(np.float32)


def still(rng, frm, to, dirs=360):
    """Ranges along the rays from the poses `frm`, as they would be seen
    from the poses `to` if nothing moved: the nearest point on each ray."""
    a = np.radians(np.arange(dirs))[None]
    px = frm[:, 0:1] + rng * np.cos(a + frm[:, 2:3])
    py = frm[:, 1:2] + rng * np.sin(a + frm[:, 2:3])
    qx, qy = px - to[:, 0:1], py - to[:, 1:2]
    r = np.hypot(qx, qy)
    k = ((np.degrees(np.arctan2(qy, qx) - to[:, 2:3]) + 0.5) % 360).astype(int) % dirs
    out = np.full(rng.shape, np.inf, np.float32)
    fin = np.isfinite(r)
    rows = np.broadcast_to(np.arange(len(rng))[:, None], rng.shape)
    np.minimum.at(out, (rows[fin], k[fin]), r[fin].astype(np.float32))
    return mm(out)


def move_between(d, i, j):
    """How the car believes it moves from record i to j, in its frame at i."""
    a, b = d["believed"][i], d["believed"][j]
    dx, dy = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    dh = np.angle(np.exp(1j * (b[:, 2] - a[:, 2])))
    return np.stack([dx * np.cos(a[:, 2]) + dy * np.sin(a[:, 2]), dy * np.cos(a[:, 2]) - dx * np.sin(a[:, 2]), dh],
                    1).astype(np.float32) * np.array([0.5, 0.5, 2.0], np.float32)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class Net:
    def __init__(self, n_in, hidden, dirs, rng):
        H = hidden
        self.H, self.D = H, dirs

        def w(a, b, gain=1.0):
            return (rng.standard_normal((a, b)) * gain / np.sqrt(a)).astype(np.float32)

        self.p = {
            "W1": w(n_in, H, 1.4), "b1": np.zeros(H, np.float32),
            "Wg": w(2 * H, 2 * H), "bg": np.zeros(2 * H, np.float32),
            "Wnx": w(H, H), "Wnh": w(H, H), "bn": np.zeros(H, np.float32),
            "Wa": w(H, H, 1.4), "ba": np.zeros(H, np.float32),
            "Wo": np.zeros((H, 2 * dirs), np.float32), "bo": np.zeros(2 * dirs, np.float32),
        }
        for k in AHEAD:
            self.p[f"Wp{k}"] = w(H + 3, H)
            self.p[f"bp{k}"] = np.zeros(H, np.float32)
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.steps = 0

    def step(self, x, h):
        p = self.p
        u = np.maximum(x @ p["W1"] + p["b1"], 0)
        zr = sigmoid(np.concatenate([u, h], 1) @ p["Wg"] + p["bg"])
        z, r = zr[:, :self.H], zr[:, self.H:]
        n = np.tanh(u @ p["Wnx"] + (r * h) @ p["Wnh"] + p["bn"])
        return (1 - z) * n + z * h, (x, u, h, z, r, n)

    def head(self, h):
        p = self.p
        q = np.maximum(h @ p["Wa"] + p["ba"], 0)
        o = q @ p["Wo"] + p["bo"]
        return o[:, :self.D], o[:, self.D:], (h, q)

    def head_back(self, cache, dl, dr, g):
        p = self.p
        h, q = cache
        do = np.concatenate([dl, dr], 1)
        g["Wo"] += q.T @ do
        g["bo"] += do.sum(0)
        dq = (do @ p["Wo"].T) * (q > 0)
        g["Wa"] += h.T @ dq
        g["ba"] += dq.sum(0)
        return dq @ p["Wa"].T

    def step_back(self, cache, dh, g):
        p = self.p
        x, u, h, z, r, n = cache
        dn = dh * (1 - z) * (1 - n * n)
        dz = dh * (h - n) * z * (1 - z)
        g["Wnx"] += u.T @ dn
        g["Wnh"] += (r * h).T @ dn
        g["bn"] += dn.sum(0)
        drh = dn @ p["Wnh"].T
        dr = drh * h * r * (1 - r)
        dzr = np.concatenate([dz, dr], 1)
        uh = np.concatenate([u, h], 1)
        g["Wg"] += uh.T @ dzr
        g["bg"] += dzr.sum(0)
        duh = dzr @ p["Wg"].T
        du = (dn @ p["Wnx"].T + duh[:, :self.H]) * (u > 0)
        g["W1"] += x.T @ du
        g["b1"] += du.sum(0)
        return dh * z + drh * r + duh[:, self.H:]

    def adam(self, g, rate):
        self.steps += 1
        for k in self.p:
            np.clip(g[k], -5, 5, out=g[k])
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] * g[k]
            mh = self.m[k] / (1 - 0.9 ** self.steps)
            vh = self.v[k] / (1 - 0.999 ** self.steps)
            self.p[k] -= rate * mh / (np.sqrt(vh) + 1e-8)


def loss_of(logit, delta, base, truth, weight):
    """Whether something is there (cross entropy) and how far (metres over
    half a metre and the truth's, so that the nearer it is the more a
    centimetre counts; Huber at 1 cm; where the truth has something), both
    a mean over all rays; and their gradients."""
    has = np.isfinite(truth)
    pr = sigmoid(logit)
    eps = 1e-7
    ce = -(np.where(has, np.log(pr + eps), np.log(1 - pr + eps))).mean() * weight
    dl = (pr - has) / has.size * weight
    err = np.where(has, (base + delta) * SCALE - np.where(has, truth, 0), 0)
    near = 1.0 / (0.5 + np.where(has, truth, 0))
    small = np.abs(err) < 0.01
    hub = np.where(small, 0.5 * err * err / 0.01, np.abs(err) - 0.005) * near
    count = has.size
    dr = np.where(small, err / 0.01, np.sign(err)) * near * has / count * SCALE * weight
    return ce + hub.sum() / count * weight, dl.astype(np.float32), dr.astype(np.float32)


def base_of(g):
    return np.where(np.isfinite(g), g / SCALE, 1.0).astype(np.float32)


def said(g):
    """What the grid says of whether something is there, as a logit: the
    network's is added to it, so that one that has learned nothing says
    what the grid says."""
    return np.where(np.isfinite(g), 3.0, -3.0).astype(np.float32)


def batch(net, d, starts, latent=1.0, grads=True):
    """A batch of windows of T records from `starts`: the loss, and the
    gradients where asked."""
    B = len(starts)
    h = np.zeros((B, net.H), np.float32)
    caches, hs = [], []
    for t in range(T + AHEAD[-1]):
        h, c = net.step(features(d, starts + t), h)
        caches.append(c)
        hs.append(h)
    g = {k: np.zeros_like(v) for k, v in net.p.items()}
    dhs = [np.zeros((B, net.H), np.float32) for _ in range(T)]
    total = 0.0
    for t in range(T):
        i = starts + t
        logit, delta, hc = net.head(hs[t])
        ls, dl, dr = loss_of(logit + said(d["known"][i]), delta, base_of(d["known"][i]), d["truth"][i], 1.0 / T)
        total += ls
        if grads:
            dhs[t] += net.head_back(hc, dl, dr, g)
        for k in AHEAD:
            j = i + k
            mv = move_between(d, i, j)
            inp = np.concatenate([hs[t], mv], 1)
            c = np.tanh(inp @ net.p[f"Wp{k}"] + net.p[f"bp{k}"])
            logit, delta, hc = net.head(c)
            seen = still(d["known"][i], d["mid"][i], d["mid"][j])
            ls, dl, dr = loss_of(logit + said(seen), delta, base_of(seen), d["truth"][j], 0.5 / T)
            lat = c - hs[t + k]
            total += ls + latent * 0.5 * (lat * lat).mean() / T
            if grads:
                dc = net.head_back(hc, dl, dr, g) + latent * lat / lat.size / T
                dp = dc * (1 - c * c)
                g[f"Wp{k}"] += inp.T @ dp
                g[f"bp{k}"] += dp.sum(0)
                dhs[t] += (dp @ net.p[f"Wp{k}"].T)[:, :net.H]
    if grads:
        dh = np.zeros((B, net.H), np.float32)
        for t in reversed(range(T)):
            dh = net.step_back(caches[t], dh + dhs[t], g)
    return total, g


def windows(d):
    """Every record from which T + the furthest look ahead lie in one episode."""
    n, need = d["n"], T + AHEAD[-1]
    ok = np.zeros(n, bool)
    ok[:n - need] = d["episode"][:n - need] == d["episode"][need:]
    return np.where(ok)[0]


def check(net, d, starts):
    """The gradients against differences, of a few weights of each
    (without the pull in the latent: its target is held still, which a
    difference does not know)."""
    for k in net.p:
        net.p[k] = net.p[k].astype(np.float64)
    _, g = batch(net, d, starts, latent=0.0)
    rng = np.random.default_rng(0)
    worst = 0.0
    for k in net.p:
        for _ in range(3):
            idx = tuple(rng.integers(0, s) for s in net.p[k].shape)
            old = net.p[k][idx]
            net.p[k][idx] = old + 1e-4
            up, _ = batch(net, d, starts, latent=0.0, grads=False)
            net.p[k][idx] = old - 1e-4
            down, _ = batch(net, d, starts, latent=0.0, grads=False)
            net.p[k][idx] = old
            num = (up - down) / 2e-4
            worst = max(worst, abs(num - g[k][idx]) / max(abs(num), abs(g[k][idx]), 1e-7))
    print(f"gradients against differences: off by {worst:.2e} at the worst")


def report(name, mask, truth, *said_by):
    """A line: of the rays in `mask` where the truth has something, what
    each of `said_by` (whether it has something, how far) makes of them."""
    there = mask & np.isfinite(truth)
    out = f"  {name:26s} {there.sum():8d} rays |"
    for has, rng in said_by:
        seen = there & has
        err = np.abs(rng - truth)[seen]
        if len(err) == 0:
            out += " none 1.000" + " " * 49 + "|"
            continue
        out += (f" none {1 - seen.sum() / max(there.sum(), 1):5.3f}, off {np.median(err) * 100:5.1f} cm,"
                f" 9 in 10 {np.percentile(err, 90) * 100:6.1f}, >25 cm {np.mean(err > 0.25):5.3f} |")
    print(out)


def judge(net, d):
    """On whole episodes, from their start: the grid, what is known (the
    nearer of the grid and the cameras' points of now) and the network,
    now and ahead."""
    n = d["n"]
    logit = np.zeros((n, net.D), np.float32)
    delta = np.zeros((n, net.D), np.float32)
    ahead = {k: (np.zeros((n, net.D), np.float32), np.zeros((n, net.D), np.float32), np.zeros(n, bool)) for k in AHEAD}
    first = np.where(d["start"])[0]
    length = np.diff(np.r_[first, n])
    for t in range(length.max()):
        live = first[length > t] + t
        if t == 0:
            h = np.zeros((len(first), net.H), np.float32)
        hh, _ = net.step(features(d, live), h[length > t])
        h[length > t] = hh
        logit[live], delta[live], _ = net.head(hh)
        for k in AHEAD:
            ok = (length > t + k)[length > t]
            i = live[ok]
            mv = move_between(d, i, i + k)
            c = np.tanh(np.concatenate([hh[ok], mv], 1) @ net.p[f"Wp{k}"] + net.p[f"bp{k}"])
            ahead[k][0][i + k], ahead[k][1][i + k], _ = net.head(c)
            ahead[k][2][i + k] = True
    truth, grid, known, who = d["truth"], d["grid"], d["known"], d["who"]
    edge = np.stack([data.body_edge(k) for k in range(3)])[d["kind"]]
    guess = (base_of(known) + delta) * SCALE
    has = logit + said(known) > 0
    cols = ((np.isfinite(grid), grid), (np.isfinite(known), known), (has, guess))
    print("now: where the truth has something | the grid | what is known | the network")
    report("all", np.ones_like(has), truth, *cols)
    report("within 2 m of the body", truth - edge < 2.0, truth, *cols)
    report("within 0.5 m of the body", truth - edge < 0.5, truth, *cols)
    report("what stands", who == 0, truth, *cols)
    report("what moves", who > 0, truth, *cols)
    report("where nothing is known", ~np.isfinite(known), truth, *cols)
    empty = ~np.isfinite(truth)
    print(f"  where the truth has nothing: the grid has something on {np.mean(np.isfinite(grid)[empty]):5.3f}, "
          f"what is known on {np.mean(np.isfinite(known)[empty]):5.3f}, the network on {np.mean(has[empty]):5.3f}")
    # The gap, of the rays: the least room between the body and what is there.
    room_true = np.where(np.isfinite(truth), truth - edge, np.inf).min(1)
    m = room_true < 1.0
    for name, room in (("the grid", np.where(np.isfinite(grid), grid - edge, np.inf).min(1)),
                       ("what is known", np.where(np.isfinite(known), known - edge, np.inf).min(1)),
                       ("the network", np.where(has, guess - edge, np.inf).min(1))):
        e = room[m] - room_true[m]
        print(f"  the room round the body where it is under 1 m ({m.sum()} records), {name}: more than there is by "
              f"10 cm or more in {np.mean(e > 0.10):5.3f}, by 30 cm or more in {np.mean(e > 0.30):5.3f}; less by 10 cm "
              f"or more in {np.mean(e < -0.10):5.3f}; median off {np.median(np.abs(e)) * 100:4.1f} cm")
    for k in AHEAD:
        lg, dl, ok = ahead[k]
        j = np.where(ok)[0]
        i = j - k
        was = still(grid[i], d["mid"][i], d["mid"][j])
        base = still(known[i], d["mid"][i], d["mid"][j])
        guess = (base_of(base) + dl[j]) * SCALE
        there = lg[j] + said(base) > 0
        cols = ((np.isfinite(was), was), (np.isfinite(base), base), (there, guess))
        print(f"{k * d['dt']:.0f} s ahead: where the truth will have something | the grid of now, seen from there "
              f"| what is known now, seen from there | the network")
        report("all", np.ones_like(base, bool), truth[j], *cols)
        report("within 2 m of the body", truth[j] - edge[j] < 2.0, truth[j], *cols)
        report("what moves", who[j] > 0, truth[j], *cols)
        empty = ~np.isfinite(truth[j])
        print(f"  where the truth will have nothing: the grid has something on {np.mean(np.isfinite(was)[empty]):5.3f}, "
              f"what is known on {np.mean(np.isfinite(base)[empty]):5.3f}, the network on {np.mean(there[empty]):5.3f}")


def from_gpu(path, dirs):
    """A network of belief.bin's weights (belief.mojo: a row an output unit)."""
    raw = np.fromfile(path, dtype=np.uint8)
    assert raw[:4].tobytes() == b"PRKB", "not a belief.bin"
    H, n_in, d = [int(v) for v in raw[4:16].view("<i4")]
    assert d == dirs
    w = raw[16:].view("<f4")
    net = Net(n_in, H, dirs, np.random.default_rng(0))
    at = 0

    def take(rows, cols):
        nonlocal at
        m = w[at:at + rows * cols].reshape(rows, cols).T.copy()
        at += rows * cols
        return m

    for name, rows, cols in (("W1", H, n_in), ("Wg", 2 * H, 2 * H), ("Wnx", H, H), ("Wnh", H, H), ("Wa", H, H),
                             ("Wo", 2 * dirs, H), ("Wp5", H, H + 3), ("Wp10", H, H + 3)):
        net.p[name] = take(rows, cols)
    for name, size in (("b1", H), ("bg", 2 * H), ("bn", H), ("ba", H), ("bo", 2 * dirs), ("bp5", H), ("bp10", H)):
        net.p[name] = w[at:at + size].copy()
        at += size
    return net


def judge_only():
    """python3 belief.py judge test.bin belief.bin [batch]: the loss of the
    batch learn.ent calls held out (which should be its number), and the
    network against the grid."""
    test = data.load(sys.argv[2])
    prepare(test)
    net = from_gpu(sys.argv[3], test["dirs"])
    B = int(sys.argv[4]) if len(sys.argv) > 4 else 128
    w = windows(test)
    stride = max(len(w) // B, 1)
    held, _ = batch(net, test, w[(np.arange(B) * stride) % len(w)], latent=0.0, grads=False)
    print(f"held out {held:.6f}")
    judge(net, test)


def main():
    if sys.argv[1] == "judge":
        return judge_only()
    train, test = data.load(sys.argv[1]), data.load(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    hidden = int(sys.argv[4]) if len(sys.argv) > 4 else 384
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    prepare(train)
    prepare(test)
    rng = np.random.default_rng(seed)
    n_in = features(train, np.arange(2)).shape[1]
    small = Net(n_in, 12, train["dirs"], np.random.default_rng(0))
    check(small, train, windows(train)[[0, 500]])
    net = Net(n_in, hidden, train["dirs"], rng)
    w, wt = windows(train), windows(test)
    print(f"{train['n']} records to learn from ({len(w)} windows), {test['n']} to be judged on; {n_in} inputs, "
          f"{hidden} hidden, {sum(v.size for v in net.p.values())} weights")
    B = 48
    per = max(len(w) // (B * T) * 2, 1)
    began = time.time()
    for epoch in range(epochs):
        rate = 1e-3 * min(1.0, (epoch + 1) / 2) * (0.5 ** (epoch // max(epochs // 4, 1)))
        total = 0.0
        for _ in range(per):
            ls, g = batch(net, train, rng.choice(w, B, replace=False))
            net.adam(g, rate)
            total += ls
        held, _ = batch(net, test, wt[:: max(len(wt) // 96, 1)][:96], grads=False)
        print(f"epoch {epoch + 1}: loss {total / per:.4f}, held out {held:.4f}, {time.time() - began:.0f} s", flush=True)
    judge(net, test)
    np.savez("belief.npz", **net.p)


if __name__ == "__main__":
    main()
