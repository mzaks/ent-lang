"""The planner of plan.ent with what the world model would have if it
were perfect: the moves as the maze makes them, and a cost from where he
is instead of from latents. Each step every sequence of `horizon` actions
is tried, costed by its tiles' squared distance to the goal summed over
its steps, and the first action of the cheapest taken (ties to the lower
action, 0 right .. 3 up), at most `budget` steps; goals as plan.ent draws
them, 8 to 16 steps away through the maze, by turns mostly across and
mostly up or down. The costs:

- maze: the way through the maze (a latent whose distance were the way);
- flat: the straight line on the grid (a latent laid out as a flat map);
- squeezed: as flat, a column counting `squeeze` of a row (the learned
  latent: a step across moves it about 0.3 of a step up or down).

    python3 examples/jepa/check/plan_oracle.py [goals [horizon [budget]]]

Needs numpy. The maze is read from pacenv.ent, next to this folder.
"""
import os
import re
import sys
from collections import deque

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
ROWS = re.findall(r'"([^"]{28})"', open(os.path.join(here, "..", "pacenv.ent")).read())
MOVES = ((1, 0), (0, 1), (-1, 0), (0, -1))  # right, down, left, up


def is_open(c, r):
    return 0 <= r <= 30 and ROWS[r][c % 28] not in "#-"


def step(c, r, a):
    n = ((c + MOVES[a][0]) % 28, r + MOVES[a][1])
    return n if is_open(*n) else (c, r)


def ways_from(t):
    d = {t: 0}
    q = deque([t])
    while q:
        c, r = q.popleft()
        for a in range(4):
            n = step(c, r, a)
            if n not in d:
                d[n] = d[(c, r)] + 1
                q.append(n)
    return d


def goals(count, seed=1):
    rng = np.random.default_rng(seed)
    tiles = [(c, r) for r in range(31) for c in range(28) if is_open(c, r)]
    reach = ways_from((13, 23))
    tiles = [t for t in tiles if t in reach]
    out = []
    while len(out) < count:
        across = len(out) % 2 == 0
        s = tiles[rng.integers(len(tiles))]
        d = ways_from(s)
        pick = [t for t, w in d.items() if 8 <= w <= 16 and
                ((abs(t[0] - s[0]) >= 2 * abs(t[1] - s[1])) if across
                 else (abs(t[1] - s[1]) >= 2 * abs(t[0] - s[0])))]
        if pick:
            out.append((across, s, pick[rng.integers(len(pick))]))
    return out


def run(cost, horizon, budget, todo):
    tiles = list(ways_from((13, 23)))
    result = {True: [0, 0, 0, 0], False: [0, 0, 0, 0]}  # reached, steps, tried, left
    for across, start, goal in todo:
        way = ways_from(goal)
        # The cheapest of the sequences of h actions from each tile, h from
        # 1 to horizon - 1 (the moves are certain: the same as trying them
        # all, ties to the lower first action).
        here = {t: cost(t, goal, way) for t in tiles}
        rest = {t: 0.0 for t in tiles}
        for _ in range(horizon - 1):
            rest = {t: min(here[step(*t, a)] + rest[step(*t, a)] for a in range(4)) for t in tiles}
        at = start
        steps = 0
        while at != goal and steps < budget:
            totals = [here[step(*at, a)] + rest[step(*at, a)] for a in range(4)]
            first = totals.index(min(totals))
            at = step(*at, first)
            steps += 1
        k = result[across]
        k[2] += 1
        k[3] += way[at]
        if at == goal:
            k[0] += 1
            k[1] += steps
    return result


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    horizon = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    budget = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    squeeze = 0.29
    todo = goals(count)
    costs = {
        "maze": lambda t, g, way: float(way[t]) ** 2,
        "flat": lambda t, g, way: float(t[0] - g[0]) ** 2 + float(t[1] - g[1]) ** 2,
        "squeezed": lambda t, g, way: (squeeze * (t[0] - g[0])) ** 2 + float(t[1] - g[1]) ** 2,
    }
    far = {True: 0, False: 0}
    for across, s, g in todo:
        far[across] += ways_from(s)[g]
    for name, cost in costs.items():
        res = run(cost, horizon, budget, todo)
        line = []
        for across, label in ((True, "across"), (False, "up or down")):
            reached, steps, tried, left = res[across]
            line.append("%s reached %d of %d (in %.1f steps), way left %.1f of %.1f"
                        % (label, reached, tried, steps / max(reached, 1), left / tried,
                           far[across] / tried))
        print("%-8s horizon %d: %s" % (name, horizon, "; ".join(line)))


main()
