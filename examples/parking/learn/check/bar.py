"""What believe.ent's grid knows of what is round the vehicle, held
against the truth: the bar a learned belief has to clear.

  python3 bar.py parking.bin

Along the 360 rays of every record: where the truth has something
within 15 m, whether the grid has anything there and how far off; where
the truth has nothing, whether the grid has something. The same for
what is near the body (within 2 m and half a metre of it) and for what
moves. Then the gap: how near the body
truly is to the nearest thing against what the grid says, in the
records where it is nearer than a metre. Then what moves, ahead: where
it will be in 1 and 2 seconds against where it is now (which is all a
grid can say).
"""
import sys
import numpy as np
import data

d = data.load(sys.argv[1])
n, dirs = d["n"], d["dirs"]
t, g, who = d["truth"], d["grid"], d["who"]
edge = np.stack([data.body_edge(k) for k in range(3)])[d["kind"]]
print(f"{n} records, {d['episode'].max() + 1} episodes, {d['dt']:.1f} s apart")
last = np.r_[d["start"][1:], True]
print(f"parked {d['parked'][last].mean():.2f} of the episodes, gave up {d['gave_up'][last].mean():.2f}, "
      f"touched in {np.mean(d['hits'][last] > 0):.2f}")


def line(name, mask):
    there = mask & np.isfinite(t)
    seen = there & np.isfinite(g)
    err = np.abs(g - t)[seen]
    if there.sum() == 0:
        print(f"  {name:34s} none")
        return
    print(f"  {name:34s} {there.sum():9d} rays: the grid has none on {1 - seen.sum() / there.sum():5.3f}; "
          f"else off by {np.median(err) * 100:5.1f} cm (median), {np.percentile(err, 90) * 100:6.1f} (9 in 10), "
          f"over 25 cm {np.mean(err > 0.25):5.3f}")


print("where the truth has something:")
everything = np.ones_like(t, bool)
near = t - edge < 2.0
line("all", everything)
line("within 2 m of the body", near)
line("within 0.5 m of the body", t - edge < 0.5)
line("what stands", who == 0)
line("what moves", who > 0)

empty = ~np.isfinite(t)
ghost = empty & np.isfinite(g)
print(f"where the truth has nothing within 15 m: the grid has something on {ghost.sum() / max(empty.sum(), 1):5.3f} of {empty.sum()} rays")
# Something much nearer in the grid than in truth (a thing that is not there).
both = np.isfinite(t) & np.isfinite(g)
print(f"the grid has something more than 25 cm nearer than the truth on {np.mean((t - g)[both] > 0.25):5.3f} of the rays where both have something")

print("the gap (records with the body within 1 m of something):")
m = d["gap"] < 1.0
e = d["reads"][m] - d["gap"][m]
print(f"  {m.sum()} records: the grid says more room than there is by 10 cm or more in {np.mean(e > 0.10):5.3f}, "
      f"by 30 cm or more in {np.mean(e > 0.30):5.3f}; less room by 10 cm or more in {np.mean(e < -0.10):5.3f}; "
      f"median off {np.median(np.abs(e)) * 100:4.1f} cm")

# What moves, ahead: the truth k records on, seen from where the vehicle
# is then, against the truth now turned and shifted by how the vehicle
# moved (a still world). On the rays that a mover is on, now or then.
print("what moves, ahead (a still world against what comes):")
x, y, h = d["pose"].T
mid = data.MIDDLE[d["kind"]]
mx, my = x + mid * np.cos(h), y + mid * np.sin(h)
a = np.radians(np.arange(dirs))
for ahead in (5, 10):
    ok = np.zeros(n, bool)
    ok[:-ahead] = d["episode"][:-ahead] == d["episode"][ahead:]
    i = np.where(ok)[0]
    j = i + ahead
    # The points seen now, in the place; then from the pose of then.
    px = mx[i, None] + t[i] * np.cos(a[None] + h[i, None])
    py = my[i, None] + t[i] * np.sin(a[None] + h[i, None])
    qx, qy = px - mx[j, None], py - my[j, None]
    r = np.hypot(qx, qy)
    ang = (np.degrees(np.arctan2(qy, qx) - h[j, None]) + 0.5) % 360
    k = ang.astype(int) % dirs
    still = np.full((len(i), dirs), np.inf, np.float32)
    rows = np.repeat(np.arange(len(i)), dirs).reshape(len(i), dirs)
    fin = np.isfinite(r)
    np.minimum.at(still, (rows[fin], k[fin]), r[fin].astype(np.float32))
    comes = who[j] > 0
    there = comes & np.isfinite(t[j])
    missed = there & ((still - t[j] > 0.5) | ~np.isfinite(still))
    print(f"  {ahead * d['dt']:.0f} s on: on {there.sum()} rays something that moves is nearest; a still world has nothing "
          f"within 50 cm before it on {missed.sum() / max(there.sum(), 1):5.3f}")
