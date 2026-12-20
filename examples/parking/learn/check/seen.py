"""What the cameras report now, put along the 360 rays from the body's
middle (each ray's point where sense.ent has it, the nearest in each
degree), against the truth: on the rays where the grid has nothing, and
on what moves. How much of what the grid lacks is in sight now?

  python3 seen.py parking.bin
"""
import sys
import numpy as np
import data

d = data.load(sys.argv[1])
n = min(d["n"], 20000)
s = data.cameras_now(d, 0, n)
t, g, who = d["truth"][:n], d["grid"][:n], d["who"][:n]
edge = np.stack([data.body_edge(k) for k in range(3)])[d["kind"][:n]]


def line(name, mask):
    there = mask & np.isfinite(t)
    for label, v in (("the grid", g), ("the cameras now", s), ("the nearer of both", np.minimum(g, s))):
        seen = there & np.isfinite(v)
        err = np.abs(v - t)[seen]
        if err.size == 0:
            print(f"  {name:28s} {there.sum():8d} rays, {label:18s}: none 1.000")
            continue
        print(f"  {name:28s} {there.sum():8d} rays, {label:18s}: none {1 - seen.sum() / max(there.sum(), 1):5.3f}, "
              f"off {np.median(err) * 100:5.1f} cm, 9 in 10 {np.percentile(err, 90) * 100:6.1f}, >25 cm {np.mean(err > 0.25):5.3f}")


line("all", np.ones_like(t, bool))
line("where the grid has none", ~np.isfinite(g))
line("within 2 m of the body", t - edge < 2.0)
line("within 0.5 m of the body", t - edge < 0.5)
line("what moves", who > 0)
