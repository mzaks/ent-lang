"""A level of Doom as a grid of tiles for the maze circuit (check/doom.py):
read from the WAD, the tiles where the player can stand, the edges he can
walk, and what he sees from where he is.

  python3 examples/analog/check/doom_map.py [map=1] [tile=64] [wad=...]

prints the grid (`#` no tile, `.` a tile, `D` one in a door, `S` where he
starts, `X` before the exit's switch) and whether the exit is reached.
"""
import math
import os
import struct
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
WAD = os.path.join(ROOT, "build", "doom", "wad", "doom1.wad")
# The player: half as wide, as high, and the step he climbs.
RADIUS, HEIGHT, STEP = 16, 56, 24
# The lines that are doors opened by hand (P_UseSpecialLine: the plain
# ones; not those that want a key), and the switch that ends the level.
DOORS = {1, 31, 117, 118}
EXIT = {11, 51}
# The doors that want a key, and the key; the things that are the keys.
LOCKED = {26: "blue", 32: "blue", 27: "yellow", 34: "yellow", 28: "red", 33: "red"}
KEYS = {5: "blue", 40: "blue", 6: "yellow", 39: "yellow", 13: "red", 38: "red"}
# The switches that open the doors of their tag for good (pressed: the
# key to those doors, as it were: "switch <tag>").
SWITCHES = {103, 61}
# The lines that send the floors of their tag down and up again: lifts.
LIFTS = {10, 21, 62, 88, 120, 121, 123}
# The things that stand in his way and stay (info.c: MF_SOLID, not the
# monsters), and half their width: barrels, lamps, columns, torches,
# trees, what hangs or is impaled.
SOLID = {2035: 10, 70: 10, 2028: 16, 85: 16, 86: 16, 48: 16, 30: 16, 31: 16, 32: 16, 33: 16,
         36: 16, 37: 16, 41: 16, 42: 16, 43: 16, 44: 16, 45: 16, 46: 16, 47: 16, 54: 32, 55: 16,
         56: 16, 57: 16, 25: 16, 26: 16, 27: 16, 28: 16, 29: 16, 49: 16, 50: 16, 51: 16, 52: 16,
         53: 16, 35: 16}


class Level:
    def __init__(self, wad, name):
        data = open(wad, "rb").read()
        count, table = struct.unpack_from("<ii", data, 4)
        lumps = []
        for k in range(count):
            at, size = struct.unpack_from("<ii", data, table + k * 16)
            lumps.append((data[table + k * 16 + 8:table + k * 16 + 16].rstrip(b"\0").decode(), at, size))
        first = [k for k, lump in enumerate(lumps) if lump[0] == name][0]

        def lump(offset, form):
            _, at, size = lumps[first + offset]
            width = struct.calcsize(form)
            return [struct.unpack_from(form, data, at + k * width) for k in range(size // width)]
        self.things = lump(1, "<hhhhh")
        lines = lump(2, "<hhhhhhh")
        sides = lump(3, "<hh8s8s8sh")
        vertices = lump(4, "<hh")
        sectors = lump(8, "<hh8s8shhh")
        self.floor = np.array([s[0] for s in sectors], float)
        self.ceiling = np.array([s[1] for s in sectors], float)
        self.x1 = np.array([vertices[l[0]][0] for l in lines], float)
        self.y1 = np.array([vertices[l[0]][1] for l in lines], float)
        self.x2 = np.array([vertices[l[1]][0] for l in lines], float)
        self.y2 = np.array([vertices[l[1]][1] for l in lines], float)
        self.flags = np.array([l[2] for l in lines])
        self.special = np.array([l[3] for l in lines])
        front = np.array([sides[l[5]][5] for l in lines])
        back = np.array([sides[l[6]][5] if l[6] >= 0 else -1 for l in lines])
        self.front, self.back = front, back
        tag = np.array([l[4] for l in lines])
        of_tag = np.array([s[6] for s in sectors])
        shut = self.ceiling <= self.floor
        # (A door: the sector behind a line that opens one, shut. `lock`:
        # what he needs for it, where anything: a key, a switch pressed.)
        self.door = np.zeros(len(sectors), bool)
        self.lock = {}
        # (The doors that stay open once opened; the others shut again.)
        self.stay = set()
        self.switches = []
        for k in range(len(lines)):
            special = int(self.special[k])
            if (special in DOORS or special in LOCKED) and back[k] >= 0 and shut[back[k]]:
                self.door[back[k]] = True
                if special in LOCKED:
                    self.lock[int(back[k])] = LOCKED[special]
                if special in (31, 32, 33, 34, 118):
                    self.stay.add(int(back[k]))
            if special in SWITCHES and (shut & (of_tag == tag[k])).any():
                for sector in np.nonzero(shut & (of_tag == tag[k]))[0]:
                    self.door[sector] = True
                    self.lock[int(sector)] = f"switch {tag[k]}"
                    self.stay.add(int(sector))
                self.switches.append((f"switch {tag[k]}", (self.x1[k] + self.x2[k]) / 2,
                                      (self.y1[k] + self.y2[k]) / 2,
                                      self.y2[k] - self.y1[k], -(self.x2[k] - self.x1[k])))
        self.keys = [(KEYS[t[3]], float(t[0]), float(t[1])) for t in self.things if t[3] in KEYS]
        # (A lift: where its floor is when it is down, the lowest floor
        # next to it. A line at one is crossed with the lift up or down.)
        lift = np.zeros(len(sectors), bool)
        for k in range(len(lines)):
            if int(self.special[k]) in LIFTS:
                lift |= of_tag == tag[k]
        low = self.floor.copy()
        for k in range(len(lines)):
            if back[k] >= 0:
                for mine, other in ((front[k], back[k]), (back[k], front[k])):
                    if lift[mine]:
                        low[mine] = min(low[mine], self.floor[other])
        ceiling = self.ceiling.copy()
        ceiling[self.door] = self.floor[self.door] + 72
        two = back >= 0
        b = np.where(two, back, front)
        opening = np.minimum(ceiling[front], ceiling[b]) - np.maximum(self.floor[front], self.floor[b])
        step = np.abs(self.floor[front] - self.floor[b])
        for down_front, down_back in ((True, False), (False, True), (True, True)):
            fl_front = np.where(down_front, low[front], self.floor[front])
            fl_back = np.where(down_back, low[b], self.floor[b])
            other = np.abs(fl_front - fl_back)
            better = other < step
            step = np.where(better, other, step)
            opening = np.where(better, np.minimum(ceiling[front], ceiling[b]) -
                               np.maximum(fl_front, fl_back), opening)
        # A line the player does not get across, and one he does not see across.
        self.solid = ~two | ((self.flags & 1) != 0) | (opening < HEIGHT) | (step > STEP)
        self.wall = ~two | (np.minimum(self.ceiling[front], self.ceiling[b]) <=
                            np.maximum(self.floor[front], self.floor[b])) & \
            ~(self.door[front] | self.door[b])
        # (Into a door he sees, not through it: a door's lines.)
        self.doorline = two & (self.door[front] | self.door[b]) & ~(self.door[front] & self.door[b])
        # (Which door each of them is of: its sector.)
        self.doorof = np.where(self.doorline, np.where(self.door[np.maximum(back, 0)], back, front), -1)
        self.blocks = [(float(t[0]), float(t[1]), SOLID[t[3]]) for t in self.things if t[3] in SOLID]
        start = [t for t in self.things if t[3] == 1][0]
        self.start = (float(start[0]), float(start[1]), start[2])
        self.exits = [((self.x1[k] + self.x2[k]) / 2, (self.y1[k] + self.y2[k]) / 2,
                       # (To the right of the line: its front.)
                       (self.y2[k] - self.y1[k]), -(self.x2[k] - self.x1[k]))
                      for k in range(len(lines)) if self.special[k] in EXIT]

    def crossed(self, x, y, tx, ty, which):
        """Which of the lines `which` (a mask) the way from (x, y) to each
        of the points (tx, ty) crosses: a row for each point."""
        x1, y1, x2, y2 = (v[which] for v in (self.x1, self.y1, self.x2, self.y2))
        dx, dy = tx[:, None] - x, ty[:, None] - y
        ex, ey = x2 - x1, y2 - y1
        denominator = dx * ey - dy * ex
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((x1 - x) * ey - (y1 - y) * ex) / denominator
            u = ((x1 - x) * dy - (y1 - y) * dx) / denominator
        return (denominator != 0) & (t > 0) & (t < 1) & (u >= 0) & (u <= 1)

    def sees(self, x, y, tx, ty, opened=(), eye=41.0, height=56.0):
        """Whether from (x, y), his eyes `eye` over the floor there, any
        of a thing at (tx, ty) of that height on its floor is seen: over
        and under what is between (P_CheckSight's slopes), no wall and
        no door that is not one of `opened` in the way."""
        mine, its = self.sector_at(x, y), self.sector_at(tx, ty)
        if mine < 0 or its < 0:
            return False
        z = self.floor[mine] + eye
        dx, dy = tx - x, ty - y
        ex, ey = self.x2 - self.x1, self.y2 - self.y1
        denominator = dx * ey - dy * ex
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((self.x1 - x) * ey - (self.y1 - y) * ex) / denominator
            u = ((self.x1 - x) * dy - (self.y1 - y) * dx) / denominator
        hit = (denominator != 0) & (t > 0) & (t < 1) & (u >= 0) & (u <= 1)
        bottom, top = self.floor[its] - z, self.floor[its] + height - z
        for k in np.nonzero(hit)[0]:
            front, back = self.front[k], self.back[k]
            if back < 0:
                return False
            ceilings = []
            for sector in (front, back):
                if self.door[sector]:
                    if sector not in opened:
                        return False
                    ceilings.append(self.floor[sector] + 72)
                else:
                    ceilings.append(self.ceiling[sector])
            low = max(self.floor[front], self.floor[back])
            high = min(ceilings)
            if high <= low:
                return False
            bottom = max(bottom, (low - z) / t[k])
            top = min(top, (high - z) / t[k])
            if top <= bottom:
                return False
        return True

    def stands(self, px, py):
        """Whether the player stands at each of the points: his square
        touches no line he does not get across, and no thing in his way."""
        ok = np.ones(len(px), bool)
        for bx, by, half in self.blocks:
            ok &= (np.abs(px - bx) >= half + RADIUS) | (np.abs(py - by) >= half + RADIUS)
        x1, y1, x2, y2 = (v[self.solid] for v in (self.x1, self.y1, self.x2, self.y2))
        for k in range(len(px)):
            x, y = px[k], py[k]
            near = (np.minimum(x1, x2) < x + RADIUS) & (np.maximum(x1, x2) > x - RADIUS) & \
                (np.minimum(y1, y2) < y + RADIUS) & (np.maximum(y1, y2) > y - RADIUS)
            for j in np.nonzero(near)[0] if ok[k] else ():
                # (The line against the square: its ends on one side of it, or not.)
                ex, ey = x2[j] - x1[j], y2[j] - y1[j]
                sides = [(cx - x1[j]) * ey - (cy - y1[j]) * ex
                         for cx in (x - RADIUS, x + RADIUS) for cy in (y - RADIUS, y + RADIUS)]
                if min(sides) < 0 < max(sides):
                    ok[k] = False
                    break
        return ok

    def sector_at(self, x, y):
        """The sector a point is in: by the nearest line a ray to the
        right meets, the side of it the point is on."""
        x1, y1, x2, y2 = self.x1, self.y1, self.x2, self.y2
        spans = ((y1 > y) != (y2 > y))
        with np.errstate(divide="ignore", invalid="ignore"):
            at = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        hit = spans & (at > x)
        if not hit.any():
            return -1
        k = np.argmin(np.where(hit, at, np.inf))
        # (Going up the line, the point is to its left: the back.)
        return int(self.back[k] if (y2[k] > y1[k]) else self.front[k])


class Grid:
    """The tiles of a level: `open_` their columns and rows, `edges` the
    pairs he walks between, `rows` the maze as maze.py reads it."""

    def __init__(self, level, tile):
        self.level, self.tile = level, tile
        solid = level.solid
        self.x0 = math.floor(min(level.x1.min(), level.x2.min()) / tile) * tile
        self.y1 = math.ceil(max(level.y1.max(), level.y2.max()) / tile) * tile
        cols = int((max(level.x1.max(), level.x2.max()) - self.x0) // tile) + 1
        rows = int((self.y1 - min(level.y1.min(), level.y2.min())) // tile) + 1
        cells = [(c, r) for r in range(rows) for c in range(cols)]
        # A tile's place: the middle of its square where he stands there,
        # else the nearest place in it, by eighths of a tile, where he does
        # (a passage is not always where the squares are).
        offsets = sorted(((dx, dy) for dx in range(-3, 4) for dy in range(-3, 4)),
                         key=lambda d: (d[0] ** 2 + d[1] ** 2, d))
        self.place = {}
        left = cells
        for dx, dy in offsets:
            if not left:
                break
            px = np.array([self.x0 + (c + 0.5 + dx / 8) * tile for c, r in left])
            py = np.array([self.y1 - (r + 0.5 + dy / 8) * tile for c, r in left])
            inside = np.array([level.sector_at(x, y) >= 0 for x, y in zip(px, py)])
            stands = np.zeros(len(left), bool)
            stands[inside] = level.stands(px[inside], py[inside])
            for p, ok, x, y in zip(left, stands, px, py):
                if ok:
                    self.place[p] = (float(x), float(y))
            left = [p for p in left if p not in self.place]
        standing = set(self.place)
        # (An edge: he stands all the way between the two, straight, or
        # round a corner: along one axis first, then the other. `bend`:
        # the corner of such a way.)
        edges = set()
        self.bend = {}
        for (c, r) in sorted(standing):
            for n in ((c + 1, r), (c, r + 1)):
                if n in standing:
                    a, b = self.place[(c, r)], self.place[n]
                    # (Or by some place near where the squares meet: a
                    # passage askew, as a door across a corner.)
                    mx, my = self.x0 + max(c, n[0]) * tile, self.y1 - max(r, n[1]) * tile
                    if n[0] == c:
                        mx += tile / 2
                    else:
                        my -= tile / 2
                    near = sorted(((dx, dy) for dx in range(-40, 41, 16) for dy in range(-40, 41, 16)),
                                  key=lambda d: (d[0] ** 2 + d[1] ** 2, d))
                    for corner in [None, (b[0], a[1]), (a[0], b[1])] + [(mx + dx, my + dy) for dx, dy in near]:
                        if self.walks([a, corner, b] if corner else [a, b]):
                            edges.add(((c, r), n))
                            if corner:
                                self.bend[((c, r), n)] = self.bend[(n, (c, r))] = corner
                            break
        # (Only what he reaches from where he starts.)
        start = self.cell(level.start[0], level.start[1])
        if start not in standing:
            start = min(standing, key=lambda p: (self.place[p][0] - level.start[0]) ** 2 +
                        (self.place[p][1] - level.start[1]) ** 2)
        reach, queue = {start}, [start]
        while queue:
            p = queue.pop()
            for a, b in edges:
                n = b if a == p else a if b == p else None
                if n and n not in reach:
                    reach.add(n)
                    queue.append(n)
        self.start = start
        self.open_ = sorted(reach, key=lambda p: (p[1], p[0]))
        self.edges = sorted((a, b) for a, b in edges if a in reach and b in reach)
        # (maze.py takes a tile for each open square of its rows, and an
        # edge for each two side by side: a wall's row and column between
        # the tiles keep those apart that have no edge.)
        self.cols, self.rows_ = cols, rows
        self.door = {p for p in self.open_ if level.door[level.sector_at(*self.centre(p))]}
        self.goal = None
        best = None
        for mx, my, nx, ny in level.exits:
            p, d = self.before(mx, my, nx, ny)
            if p and (best is None or d < best):
                best, self.goal, self.switch = d, p, (mx, my)
        # What he needs for an edge: where the way between its tiles goes
        # through a door with a lock.
        self.locked = {}
        mask = level.doorline & np.isin(level.doorof, list(level.lock))
        for a, b in self.edges:
            way = [self.place[a], self.bend.get((a, b)), self.place[b]]
            way = [p for p in way if p]
            for p in (a, b):
                sector = level.sector_at(*self.place[p])
                if sector in level.lock:
                    self.locked[(a, b)] = level.lock[sector]
            for p, q in zip(way, way[1:]):
                hit = level.crossed(p[0], p[1], np.array([q[0]]), np.array([q[1]]), mask)[0]
                for k in np.nonzero(mask)[0][hit]:
                    self.locked[(a, b)] = level.lock[int(level.doorof[k])]
        # What gives him those: (what, its tile, where in it, whether it
        # is to be pressed): the keys, walked over, and the switches.
        self.pickups = []
        here = set(self.open_)
        for what, x, y in level.keys:
            p = self.cell(x, y)
            if p in here:
                self.pickups.append((what, p, (x, y), False))
        for what, mx, my, nx, ny in level.switches:
            p, _ = self.before(mx, my, nx, ny)
            if p:
                self.pickups.append((what, p, (mx, my), True))

    def before(self, mx, my, nx, ny):
        """The tile before a switch (the middle of its line, and the way
        its front looks): the nearest one in front of it with nothing
        between, and how far; (None, 0) where none."""
        level = self.level
        length = math.hypot(nx, ny)
        best = (None, 0.0)
        for p in self.open_:
            x, y = self.centre(p)
            d = math.hypot(x - mx, y - my)
            front = (x - mx) * nx + (y - my) * ny
            if front > 0 and (best[0] is None or d < best[1]) and not level.crossed(
                    x, y, np.array([mx + nx / length]), np.array([my + ny / length]),
                    level.wall | level.doorline).any():
                best = (p, d)
        return best

    def centre(self, p):
        """A tile's place."""
        return self.place[p]

    def walks(self, points):
        """Whether he stands all along the way through the points."""
        for a, b in zip(points, points[1:]):
            count = max(int(math.hypot(b[0] - a[0], b[1] - a[1]) // 8), 1)
            steps = np.linspace(0, 1, count + 1)
            if not self.level.stands(a[0] + (b[0] - a[0]) * steps, a[1] + (b[1] - a[1]) * steps).all():
                return False
        return True

    def towards(self, x, y, mine, to):
        """Where to walk from (x, y), in the tile `mine`, to get to the
        tile `to` next to it: its place where the straight way is free,
        else the corner of their edge, else his own tile's place."""
        goal = self.place[to]
        if self.walks([(x, y), goal]):
            return goal
        corner = self.bend.get((mine, to))
        if corner and self.walks([(x, y), corner]) and math.hypot(corner[0] - x, corner[1] - y) > 4:
            return corner
        if corner and math.hypot(corner[0] - x, corner[1] - y) <= 4:
            return goal
        return self.place[mine] if math.hypot(self.place[mine][0] - x, self.place[mine][1] - y) > 4 else goal

    def cell(self, x, y):
        return (int((x - self.x0) // self.tile), int((self.y1 - y) // self.tile))

    def door_between(self, x, y, tx, ty, opened=()):
        """The door (its sector) the way from (x, y) to (tx, ty) crosses
        first that is not one of `opened`, and how far off; (-1, 0) where none."""
        level = self.level
        shut = level.doorline & ~np.isin(level.doorof, list(opened))
        hit = level.crossed(x, y, np.array([tx]), np.array([ty]), shut)[0]
        lines = np.nonzero(shut)[0][hit]
        best = (-1, 0.0)
        for k in lines:
            ex, ey = level.x2[k] - level.x1[k], level.y2[k] - level.y1[k]
            off = abs((x - level.x1[k]) * ey - (y - level.y1[k]) * ex) / math.hypot(ex, ey)
            if best[0] < 0 or off < best[1]:
                best = (int(level.doorof[k]), off)
        return best

    def maze_text(self):
        """The maze as maze.py reads it from a file: every tile food, and
        the pairs side by side with no way between."""
        here, ways = set(self.open_), set(self.edges)
        lines = ["".join("o" if (c, r) in here else "#" for c in range(self.cols))
                 for r in range(self.rows_)]
        for (c, r) in self.open_:
            for n in ((c + 1, r), (c, r + 1)):
                if n in here and ((c, r), n) not in ways:
                    lines.append(f"wall {c} {r} {n[0]} {n[1]}")
        return "\n".join(lines) + "\n"

    def picture(self):
        lines = []
        for r in range(self.rows_):
            lines.append("".join(
                "S" if (c, r) == self.start else "X" if (c, r) == self.goal else
                "D" if (c, r) in self.door else "." if (c, r) in set(self.open_) else "#"
                for c in range(self.cols)))
        return lines

    def seen(self, x, y, angle, unknown, opened=(), fov=90.0, reach=2048.0):
        """Those of the tiles `unknown` whose middle he sees from (x, y)
        looking along `angle` (degrees): within the view and its reach
        (or next to him), no wall between, and no door that is not one of
        `opened` (their sectors) but the one the tile is in."""
        if not unknown:
            return []
        level = self.level
        tx = np.array([self.centre(p)[0] for p in unknown])
        ty = np.array([self.centre(p)[1] for p in unknown])
        off = (np.degrees(np.arctan2(ty - y, tx - x)) - angle + 180) % 360 - 180
        distance = np.hypot(tx - x, ty - y)
        near = ((np.abs(off) <= fov / 2) & (distance <= reach)) | (distance <= self.tile)
        found = []
        index = np.nonzero(near)[0]
        if len(index):
            walls = level.crossed(x, y, tx[index], ty[index], level.wall).any(axis=1)
            shut = level.doorline & ~np.isin(level.doorof, list(opened))
            doors = level.crossed(x, y, tx[index], ty[index], shut).sum(axis=1)
            for k, wall, door in zip(index, walls, doors):
                if not wall and door <= (1 if unknown[k] in self.door else 0):
                    found.append(unknown[k])
        return found


def main():
    settings = dict(w.split("=", 1) for w in sys.argv[1:] if "=" in w)
    level = Level(settings.get("wad", WAD), f"E1M{settings.get('map', '1')}")
    grid = Grid(level, int(settings.get("tile", 64)))
    print("\n".join(grid.picture()))
    print(f"{len(grid.open_)} tiles, {len(grid.edges)} edges, {len(grid.door)} in doors; "
          f"starts at {grid.start}, the exit's switch before {grid.goal}")
    print(f"{len(grid.locked)} edges with a lock; what opens them:",
          ", ".join(f"{what} at {p}" for what, p, _, _ in grid.pickups) or "nothing")
    # (How far the exit is, by the edges.)
    far, queue = {grid.start: 0}, [grid.start]
    while queue:
        p = queue.pop(0)
        for a, b in grid.edges:
            n = b if a == p else a if b == p else None
            if n and n not in far:
                far[n] = far[p] + 1
                queue.append(n)
    print(f"the exit {far.get(grid.goal)} tiles off; the furthest tile {max(far.values())}")


if __name__ == "__main__":
    main()
