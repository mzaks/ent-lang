"""parking.bin (examples/parking/learn/record.ent) as numpy arrays."""
import numpy as np

SIGHTS = ["Off", "Nothing", "Silent", "Stop", "Heard", "Kerb", "Low", "Tall", "Over"]


def load(path):
    raw = np.fromfile(path, dtype=np.uint8)
    assert raw[:4].tobytes() == b"PRKJ", "not a parking.bin"
    head = raw[4:40].view("<i4")
    version, rec, rays, dirs, steps, vehicles, seed, far_mm, unit_um = [int(x) for x in head]
    assert version == 1
    body = raw[64:]
    n = len(body) // rec
    body = body[: n * rec].reshape(n, rec)
    unit = unit_um * 1e-6
    far = far_mm * 1e-3

    def f32(a, count):
        return body[:, a : a + 4 * count].copy().view("<f4").reshape(n, count)

    def u16(a, count):
        return body[:, a : a + 2 * count].copy().view("<u2").reshape(n, count)

    def ranges(a):
        r = u16(a, dirs).astype(np.float32) * unit
        r[u16(a, dirs) == 65535] = np.inf
        return r

    at_rays = 216
    at_truth = at_rays + (3 * rays + 3) // 4 * 4
    at_grid = at_truth + 5 * dirs
    flags = body[:, 0]
    d = {
        "n": n, "rays": rays, "dirs": dirs, "dt": steps / 120.0, "far": far,
        "start": (flags & 1) != 0, "touched": (flags & 2) != 0, "last": (flags & 4) != 0,
        "parked": (flags & 8) != 0, "gave_up": (flags & 16) != 0, "stopped": (flags & 32) != 0,
        "kind": body[:, 1], "suite": body[:, 2], "phase": body[:, 3],
        "vehicle": u16(4, 1)[:, 0], "round": u16(6, 1)[:, 0],
        "clock": f32(8, 1)[:, 0], "pose": f32(12, 3), "believed": f32(24, 3), "slot": f32(36, 5),
        "motion": f32(56, 2), "ask": f32(64, 2), "gap": f32(72, 1)[:, 0], "kerb": f32(76, 1)[:, 0],
        "reads": f32(80, 1)[:, 0], "hits": body[:, 84:88].copy().view("<i4")[:, 0],
        "movers": f32(88, 32).reshape(n, 4, 8),
        "ray_range": u16(at_rays, rays).astype(np.float32) * unit,
        "ray_sight": body[:, at_rays + 2 * rays : at_rays + 3 * rays],
        "truth": ranges(at_truth), "truth_kerb": ranges(at_truth + 2 * dirs),
        "who": body[:, at_truth + 4 * dirs : at_truth + 5 * dirs],
        "grid": ranges(at_grid), "grid_kerb": ranges(at_grid + 2 * dirs),
    }
    d["episode"] = np.cumsum(d["start"]) - 1
    return d


# The middle of a vehicle's body ahead of its rear axle (vehicles.ent):
# (wheelbase + front - rear) / 2, and its half length and half width.
MIDDLE = np.array([(2.875 + 0.841 - 0.978) / 2, (2.875 + 0.868 - 0.977) / 2, (1.873 + 0.424 - 0.398) / 2])
HALF = np.array([[4.694 / 2, 1.849 / 2], [4.720 / 2, 1.850 / 2], [2.695 / 2, 1.663 / 2]])


def body_edge(kind, dirs=360):
    """How far the body's rectangle reaches from its middle along each ray."""
    a = np.radians(np.arange(dirs))
    hl, hw = HALF[kind]
    with np.errstate(divide="ignore"):
        return np.minimum(hl / np.abs(np.cos(a)), hw / np.abs(np.sin(a)))


LENGTH = np.array([4.694, 4.720, 2.695])
WIDTH = np.array([1.849, 1.850, 1.663])
REAR = np.array([0.978, 0.977, 0.398])
# sense.ent's cameras, after the 12 ultrasonic rays: where on the body
# (along, across), where it looks and how wide (degrees); a ray each 2
# degrees, two rows a ray.
CAMERAS = [(0.6, 0.0, 0.0, 120.0), (0.47, -0.92, -70.0, 90.0), (0.47, 0.92, 70.0, 90.0),
           (0.72, -1.0, -150.0, 75.0), (0.72, 1.0, 150.0, 75.0), (0.0, 0.0, 180.0, 140.0), (1.0, 0.0, 0.0, 120.0)]


def cameras_now(d, lo=0, hi=None):
    """What the cameras have now in the records lo..hi, along the 360 rays
    from the body's middle: the nearest point in each degree, inf where
    there is none."""
    hi = d["n"] if hi is None else hi
    n = hi - lo
    kind = d["kind"][lo:hi]
    out = np.full((n, 360), np.inf, np.float32)
    rows = np.arange(n)
    at = 12
    for along, side, facing, across in CAMERAS:
        rays = int(across / 2) + 1
        for k in range(rays):
            ang = np.radians(facing - across / 2 + 2 * k)
            for half in range(2):
                col = at + 2 * k + half
                hit = d["ray_sight"][lo:hi, col] >= 6
                r = d["ray_range"][lo:hi, col].astype(np.float64)
                x = along * LENGTH[kind] - REAR[kind] + r * np.cos(ang) - MIDDLE[kind]
                y = side * WIDTH[kind] / 2 + r * np.sin(ang)
                b = ((np.degrees(np.arctan2(y, x)) + 0.5) % 360).astype(int) % 360
                np.minimum.at(out, (rows[hit], b[hit]), np.hypot(x, y)[hit].astype(np.float32))
        at += 2 * rays
    return out
