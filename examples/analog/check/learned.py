#!/usr/bin/env python3
"""A wave over a map that was learned: the places and ways examples/jepa's
Pac-Man keeps (predictor.mojo's map: a place is what his spiking
encoder's latent says of the walls around him, a way is where a step
led; no tile was ever told him), laid out as maze.py's circuit, and the
question his program asks of the map answered by the cells.

  examples/analog/check/learned.py <routes.txt> [count] [reltol=r] [reach=us] [sigma=s] [seed=n] [tag=t]

routes.txt: what learn_map writes with a file `routes.on` beside it,
every 25th time the map is asked for a way (predictor.mojo's
route_said): the place he is at, the way `route` said (its breadth-first
search: the first step of the shortest way to a place not been at in
this life; with none, to the nearest place with a way no one has
taken), then the map as it was then, each place's four ways and whether
he has been at it.

The circuit: a neuron a place of the last line's map, and between two
places that a way joins, either way, the two synapses and the two RRAM
cells of maze.py (a place has no column or row here: the netlist is of
the graph). It is game.ent's, hosted: for each line taken (`count` of
them, spread over the file; all unless given) the edges the map did not
have yet are cut, the places not been at are fed (with none in reach:
those with a way not taken), the wave goes `reach` microseconds past
his place (300), and the pairs of cells at his place say a neighbour.

Said of each: `same` the way route said; `as short` another first step
of a way as short (by a search over the edges the circuit has: the
map's ways are one-way where he has gone them one way alone, an edge
goes both); `longer`, `none` (no pair said a way), `quiet` (no wave
came to his place). Held to: none longer, none quiet where the search
has a way.
"""

import importlib.util
import os
import subprocess
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

ANALOG = os.path.dirname(HERE)
sys.path.insert(0, ANALOG)
import axon  # noqa: E402
import maze  # noqa: E402

_spec = importlib.util.spec_from_file_location("game_check", os.path.join(HERE, "game.py"))
game_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(game_check)


def read(path):
    """The lines: (here, said, ways, met), ways a list of four a place."""
    out = []
    with open(path) as file:
        for line in file:
            w = [int(x) for x in line.split()]
            if len(w) < 3 or len(w) != 3 + 5 * w[2]:
                continue
            n = w[2]
            out.append((w[0], w[1], [w[3 + 4 * i:7 + 4 * i] for i in range(n)],
                        [bool(x) for x in w[3 + 4 * n:]]))
    return out


def joined(ways):
    """The pairs of places a way joins, the lower first."""
    pairs = set()
    for i, four in enumerate(ways):
        for to in four:
            if to >= 0 and to != i:
                pairs.add((min(i, to), max(i, to)))
    return pairs


def far_from(sources, next_to, n):
    """Each place's steps to the nearest of `sources` (-1: no way)."""
    far = [-1] * n
    queue = list(sources)
    for s in queue:
        far[s] = 0
    for at in queue:
        for to in next_to[at]:
            if far[to] < 0:
                far[to] = far[at] + 1
                queue.append(to)
    return far


def main():
    words = sys.argv[1:]
    settings = dict(w.split("=", 1) for w in words if "=" in w)
    rest = [w for w in words if "=" not in w]
    lines = read(rest[0])
    count = int(rest[1]) if len(rest) > 1 else len(lines)
    reltol = settings.pop("reltol", "0.0001")
    reach = int(settings.pop("reach", "300"))
    name = "learned" + settings.pop("tag", "")
    if count < len(lines):
        lines = [lines[(k * len(lines)) // count] for k in range(count)]
    n = len(lines[-1][2])
    edges = sorted(joined(lines[-1][2]))
    number = {e: k for k, e in enumerate(edges)}
    print(f"the map: {n} places, {len(edges)} edges (of {sum(to >= 0 and to != i for i, four in enumerate(lines[-1][2]) for to in four)} ways); "
          f"{len(lines)} askings", flush=True)

    # maze.py's netlist of this graph: a place its tile (k, 0), the
    # edges these.
    open_ = [(k, 0) for k in range(n)]
    maze.tiles = lambda rows, half=None: (open_, list(open_))
    maze.edges = lambda tiles, wrap=0: [(open_[a], open_[b]) for a, b in edges]
    rows = ["." * n]
    stop = (len(lines) + 2) * maze.PERIOD
    cells = axon.Cells(True, 0.0, float(settings.pop("sigma", 0)), int(settings.pop("seed", 1)))
    text = maze.netlist(rows, repr(stop), float(settings.pop("r", 500)),
                        float(settings.pop("gs", 20e-6)), cells,
                        f"A wave over a learned map: {n} places, {len(edges)} edges",
                        float(settings.pop("k", 20)), float(settings.pop("c", 30)),
                        float(settings.pop("ug", 0.8)), False, True, False, False)
    path = os.path.join(ANALOG, "circuits", name + ".cir")
    with open(path, "w") as file:
        file.write(text)
    subprocess.run([sys.executable, os.path.join(ANALOG, "prepare.py"), name],
                   check=True, stdout=subprocess.DEVNULL)
    os.remove(path)
    folder = os.path.join(common.RUN, name)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(common.CIRCUITS, name, "circuit.net")) as file:
        net = file.read()
    game = game_check.game_text(net, rows, open_[0], [], 1, set(), 0.0, 0).split()
    game[13] = "1"
    for file_name, body in (("circuit.net", net), ("game.txt", " ".join(game) + "\n"),
                            ("run.txt", f"3 1 0 {reltol} 0.000001 1e-12 1000000 0.0 0.0 0\n")):
        with open(os.path.join(folder, file_name), "w") as file:
            file.write(body)
    circuit = subprocess.Popen([common.build()], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               text=True, cwd=folder)

    fed = set(range(n))
    severed = set()
    said = {}
    quiet = set()
    tally = {"same": 0, "as short": 0, "longer": 0, "none": 0, "quiet": 0, "no way": 0}
    began = time.time()
    for k, (here, first, ways, met) in enumerate(lines):
        m = len(ways)
        have = joined(ways)
        next_to = [[] for _ in range(n)]
        for a, b in have:
            next_to[a].append(b)
            next_to[b].append(a)
        # What is fed: the places not been at; with none he can come to,
        # those with a way not taken (-1; -3 is shut for this life).
        want = {i for i in range(m) if not met[i]}
        far = far_from(want, next_to, n)
        if far[here] < 0:
            want = {i for i in range(m) if -1 in ways[i]}
            far = far_from(want, next_to, n)
        shut = {number[e] for e in edges if e not in have}
        out = [f"dot {i} {int(i in want)}" for i in sorted(fed ^ want)]
        out += [f"cut {e} {int(e in shut)}" for e in sorted(severed ^ shut)]
        fed, severed = set(want), set(shut)
        out += [f"at {here} {reach}", "go"]
        circuit.stdin.write("\n".join(out) + "\n")
        circuit.stdin.flush()
        while True:
            word = circuit.stdout.readline().split()
            if not word:
                print("the circuit ended")
                sys.exit(1)
            if word[0] == "says":
                said[int(word[1])] = int(word[2])
                (quiet.add if word[2] == "-3" else quiet.discard)(int(word[1]))
            if word[0] == "wave":
                break
        to = said.get(here, -1)
        route_to = ways[here][first] if 0 <= first < 4 else -1
        if far[here] <= 0:
            what = "no way"
        elif here in quiet:
            what = "quiet"
        elif to < 0:
            what = "none"
        elif to == route_to:
            what = "same"
        elif far[to] == far[here] - 1:
            what = "as short"
        else:
            what = "longer"
        tally[what] += 1
        if what in ("longer", "none", "quiet") or k % 20 == 0:
            print(f"  asking {k}: at {here}, {far[here]} steps off, {len(want)} fed, "
                  f"{len(shut)} edges cut: route to {route_to}, the cells to {to}: {what} "
                  f"({time.time() - began:.0f} s)", flush=True)
    try:
        circuit.stdin.write("end\n")
        circuit.stdin.close()
    except (BrokenPipeError, ValueError):
        pass
    circuit.wait()
    asked = len(lines) - tally["no way"]
    print(f"{len(lines)} askings in {time.time() - began:.0f} s: " +
          ", ".join(f"{what} {count}" for what, count in tally.items()))
    held = tally["longer"] == 0 and tally["quiet"] == 0 and tally["none"] == 0
    print(("held: " if held else "NOT held: ") +
          f"of {asked} with a way, {tally['same'] + tally['as short']} a shortest way's first step")
    sys.exit(0 if held else 1)


if __name__ == "__main__":
    main()
