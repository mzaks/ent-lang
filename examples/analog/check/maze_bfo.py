#!/usr/bin/env python3
"""A maze's ways to its food, kept in BiFeO3 cells (maze.py cell=bfo).

  examples/analog/check/maze_bfo.py [stop] [maze=moving] [k=200] [way=0] [order=last] [parallel=1]

maze.py's circuit with models/bfo.va for the cells: an oscillator a tile,
a synapse each way between neighbours, the food's tiles fed pulses, and
on every edge two cells, one each way, nothing in series. Each cell's
state is probed (w(X...)) and read here as a chip would: its current at
2 V in that state (the model's, as devices.ent's bfo_current finds it),
the pair against each other. At maze.py's k of 200 a cell ends in the
state of the end that fired last, as IHP's does: the cell from x to y
the higher where x fired after y, so from x the way goes to y
(`order=last`). At a k of 60 it is the other way round (`order=first`):
the cell goes to the level of the highest voltage it has had, which the
steeper rise of the spike gives the one from the tile that fired first,
and the way back does not reach it; the ways are right then, but food
that moves leaves both of a pair high. Held against a breadth-first
search as check/maze.py does: from every tile the ways are to reach the
food. `parallel=1`: the model built with --parallel.
"""
import math
import os
import subprocess
import sys

import common

# (maze.py beside this is the check of that name: the generator by its path.)
import importlib.util  # noqa: E402
sys.path.insert(1, common.ANALOG)
_spec = importlib.util.spec_from_file_location("maze_generator", os.path.join(common.ANALOG, "maze.py"))
maze = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(maze)

KT = 8.617333262e-5 * 298.0


def distances(open_, food, wrap):
    dist = {p: 0 for p in food}
    front = list(food)
    near = {p: [] for p in open_}
    for x, y in maze.edges(open_, wrap):
        near[x].append(y)
        near[y].append(x)
    while front:
        nxt = []
        for p in front:
            for q in near[p]:
                if q not in dist:
                    dist[q] = dist[p] + 1
                    nxt.append(q)
        front = nxt
    return dist


def read(q, v=2.0):
    """The cell's current at 2 V in the state q (models/bfo.va's numbers)."""
    pre = 4e-8 * 1.20173e6 * 298.0 ** 2
    irt = pre * math.exp(-0.8 * (1 + 0.042 * q) / KT)
    irb = pre * math.exp(-0.85 * (1 - 0.3 * q) / KT)
    nb = 4.5 * (1 - 0.296 * q)
    rs = 600e-9 / (7e-4 * 4e-8)

    def over(u):
        i = irb * math.exp(0.077 * math.sqrt(u + 1e-18) / KT) * (1 - math.exp(-u / (nb * KT)))
        return u + 4.2 * KT * math.log1p(i / irt) + i * rs - v, i
    lo, hi = 0.0, v
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if over(mid)[0] > 0:
            hi = mid
        else:
            lo = mid
    return over(0.5 * (lo + hi))[1]


def judge(rows, edges, currents, half):
    open_, food = maze.tiles(rows, half)
    dist = distances(open_, food, maze.wrap_of(rows))
    wrong, ratios, wrong_edges = 0, [], []
    ways = {p: [] for p in open_}
    for j, (x, y) in enumerate(edges):
        ic, id_ = currents[2 * j], currents[2 * j + 1]
        # (the cell from x to y the higher: x fired first, so from y to x)
        if ic > id_:
            ways[y].append((ic / id_, x))
        else:
            ways[x].append((id_ / ic, y))
        if dist[x] == dist[y]:
            continue
        ratios.append(max(ic, id_) / min(ic, id_))
        if (dist[x] < dist[y]) != (ic > id_):
            wrong += 1
            wrong_edges.append((x, y))
    reached = extra = 0
    lost = []
    for p in open_:
        if p in food:
            continue
        here, steps, seen = p, 0, set()
        while here not in food and here not in seen and ways[here]:
            seen.add(here)
            here = max(ways[here])[1]
            steps += 1
        if here in food:
            reached += 1
            extra += steps - dist[p]
        else:
            lost.append(p)
    return wrong, wrong_edges, min(ratios), len(open_) - len(food), reached, extra, lost


def main():
    words = sys.argv[1:]
    settings = dict(w.split("=", 1) for w in words if "=" in w)
    stop = float(next((w for w in words if "=" not in w), "0.1"))
    which = settings.pop("maze", "moving")
    way = int(settings.pop("way", "0"))
    last = settings.pop("order", "last") == "last"
    parallel = settings.pop("parallel", "0") == "1"
    rows = maze.pacman_rows() if which == "pacman" else maze.MAZES[which]
    name = f"maze_{which}_bfo_check"
    subprocess.run([sys.executable, os.path.join(common.ANALOG, "maze.py"), repr(stop), name,
                    f"maze={which}", "cell=bfo", *(f"{k}={v}" for k, v in settings.items())],
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, os.path.join(common.ANALOG, "prepare.py"), name],
                   check=True, stdout=subprocess.DEVNULL)
    os.remove(os.path.join(common.ANALOG, "circuits", name + ".cir"))
    program = common.build(("--parallel",) if parallel else ())
    waves, said = common.run(program, name, way, most=1000000)
    print(said)
    if not waves:
        sys.exit(f"maze {which}: did not run")
    open_, _ = maze.tiles(rows)
    edges = maze.edges(open_, maze.wrap_of(rows))
    n = len(open_)
    moving = any(ch in "ab" for line in rows for ch in line)
    looks = [(0, stop / 2 - 1e-3), (1, stop)] if moving else [(None, stop)]
    failed = 0
    kept = []
    for half, at in looks:
        row = max((w for w in waves if w[0] <= at), key=lambda w: w[0])
        states = row[1 + n:1 + n + 2 * len(edges)]
        currents = [read(q) for q in states]
        if last:
            # (the pair read the other way round: the cell from the tile
            # that fired last the higher)
            currents = [currents[j ^ 1] for j in range(len(currents))]
        kept.append(currents)
        wrong, wrong_edges, ratio, tiles, reached, extra, lost = judge(rows, edges, currents, half)
        print(f"at {at:.3f} s: {wrong} of {len(edges)} edges read the wrong way, a pair's ratio at "
              f"least {ratio:.2f}, the states {min(states):.2f} to {max(states):.2f}; from {reached} "
              f"of {tiles} tiles the food is reached, {extra} steps more than the shortest in all" +
              (f"; lost from {lost}" if lost else ""))
        failed += bool(lost)
    if len(looks) == 2:
        d0 = distances(open_, maze.tiles(rows, 0)[1], maze.wrap_of(rows))
        d1 = distances(open_, maze.tiles(rows, 1)[1], maze.wrap_of(rows))
        turned = sum(1 for x, y in edges if d0[x] != d0[y] and d1[x] != d1[y] and
                     (d0[y] < d0[x]) != (d1[y] < d1[x]))
        cells = sum(1 for k in range(len(edges))
                    if (kept[0][2 * k] > kept[0][2 * k + 1]) != (kept[1][2 * k] > kept[1][2 * k + 1]))
        print(f"the food moved: the search turns {turned} edges, the cells {cells}")
    print(f"maze {which}: " + ("as the search" if not failed else "NOT as the search"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
