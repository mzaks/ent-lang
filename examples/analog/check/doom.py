"""Doom played by the maze's RRAM cells, the level not known beforehand:
the circuit (game.ent, hosted) has a tile for each place of the level's
floor where the player can stand (doom_map.py), all of them cut off but
those he has seen; the tiles at the edge of what he has seen are fed the
pulses, as Pac-Man's dots are, so each wave writes into the cells the way
to the nearest place where his map ends. He reads the pair at his own
tile and walks there; what he sees on the way joins the map, and an edge
he has looked past is an edge no longer: a dot eaten. Where he has been
nothing fires, so nothing calls him back. Once he sees the place before
the exit's switch, that tile alone is fed, and he goes and presses it.

  examples/analog/check/doom.py [map=1] [tile=64] [tics=4] [waves=700] [reach=300]
      [monsters=0] [reflex=0] [dodge=1] [lives=1] [dish=0] [cells=0] [sight=game] [skill=2] [reltol=r] [sigma=s] [seed=n] [tag=t] [circuit=1]

Monsters (`monsters=1`): the circuit has its second layer (maze.py
fear=1), dark where he has not seen. A monster he sees (the game's own
sight says nothing hides it, pilot.ent, and it is in his view of 90
degrees or next to him) is in his mind for 3 seconds: its tile is fed in the second layer, and held in the
first, so his way goes round it. He is frightened where the second
layer's wave comes to his tile within ten tiles' time (it is cut a
little past that); then a monster in sight is turned to and shot (the
host aims; of several the one most the way the second layer says), and
with none in sight he goes that way slowly. A monster that stands where
he does not walk is shot when seen; `reflex=1`: every one seen. One
shot at six times for nothing is left for 10 seconds. A fireball he
sees coming at him he steps aside of (the host's reflex; `dodge=0`:
not). While he has one
in mind a wave is run at every reading.

What he sees is the game's (pilot.ent: P_CheckSight from him to a tile's
place, or one of four a little off it, in his view of 90 degrees and
within 2048, or within 64): over ledges, through a door as far as it is
open. `sight=own`: this program's as below, by the walls and the doors
he has opened alone.

Keys and switches: a key or a switch that opens doors, once seen, is fed
as the edge is, and he goes there (over the key; the switch pressed). An
edge through a door with a lock is cut in the circuit until he has what
opens it; one he fails at eight times is cut for good ("no way"). The
exit seen but no wave from it at his tile: the edge is fed again until
he has more.

A wave is run only where what he knows is another than at the last one
(a tile seen, a key, a door found shut): else he reads the ways the
cells keep. And it goes no further than to him: `reach` microseconds
after his tile has fired the tiles still at rest are held for the rest
of the period (0: the whole wave).

Lives (`lives=2`): at the exit one whole wave from it is run, so that
every tile he has seen keeps the way there; then the game anew, he at
its start with no keys and the doors shut, the circuit as it was left
(what is cut, what the cells keep). He reads the ways kept; a wave only
where the circuit is to be another (a lock he has no key for now, a
tile seen for the first time). The exit seen and not reached, he goes
for the keys and switches he has seen, not the edge. Each life has its
demo and log (`demo2.lmp`, `log2.txt`).

A dish (`dish=1`): a culture (check/steer.py, cl_bridge's) turns him
where he walks: how far his way is off his heading in, the turn out. It
is trained in steer.py's turning for `train` minutes of its time first
and learns no more in the game; it turns slowly, so he walks only once
it has him within 30 degrees (`slow`). Aiming is the host's still.
`cells=1`: RRAM cell pairs in the dish's place (steer.py's Cells), as
they come and learning in the game; `cells=2`: those in the circuit
simulator, a circuit of its own (steer.py's Wired).

The game is the port's (examples/doom/check/pilot.ent), a tic at a time:
each wave of the circuit he plays `tics` tics by what the cells said.
This program is the host of both: it casts his sight over the grid (a
tile is seen when its middle is in his view of 90 degrees with no wall
between, or next to him), keeps which tiles are seen, turns him towards
the middle of the tile the cells say and walks him, and opens a door he
is led to (a door hides what is behind it until he has opened it). The
circuit only has the tiles he can ever reach: a wall he sees is not a
tile cut off but no tile.

Written where it runs (build/analog/run/doom_e1m<map><tag>): `demo.lmp`,
the game as a demo of Doom 1.9 (`-playdemo`, or DEMO1 of a WAD), and
`log.txt`, a line a wave: the tic, where he is, his tile, the tile said,
how many tiles are known and how many fed. Exit status 1 where he did
not reach the exit.

`circuit=0`: without the circuit, a breadth-first search from the fed
tiles over the tiles seen in its place (each tile's way: to a neighbour
one step nearer a fed tile): the host and the game alone, in seconds, to
try them.
"""
import importlib.util
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
import doom_map  # noqa: E402

ANALOG = os.path.dirname(HERE)
sys.path.insert(0, ANALOG)
import maze  # noqa: E402

spec = importlib.util.spec_from_file_location("game_check", os.path.join(HERE, "game.py"))
game_check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(game_check)

DOOM = os.path.join(common.ROOT, "build", "doom")
BT_ATTACK = 1
BT_USE = 2
# How long a monster he no longer sees is kept in mind, in tics; and
# within how many tiles of walking one frightens him.
MIND = 105
NEAR = 10
# The tics between two presses of `use`.
WAIT = 70


def pilot():
    """The game a tic at a time (examples/doom/check/pilot.ent), built."""
    # (Its own, so that several run at once.)
    program = os.path.join(DOOM, "run", f"pilot_{os.getpid()}")
    environment = dict(os.environ)
    environment.setdefault("ENT_BIN", os.path.join(common.ROOT, "build", "bin"))
    source = os.path.join(common.ROOT, "examples", "doom")
    subprocess.run([sys.executable, os.path.join(common.ROOT, "tools", "ent"), "build",
                    "-I", source, os.path.join(source, "check", "pilot.ent"), "-o", program],
                   check=True, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return program


def main():
    settings = dict(w.split("=", 1) for w in sys.argv[1:] if "=" in w)
    number = int(settings.pop("map", "1"))
    tile = int(settings.pop("tile", "64"))
    tics = int(settings.pop("tics", "4"))
    waves = int(settings.pop("waves", "700"))
    monsters = settings.pop("monsters", "0") == "1"
    skill = int(settings.pop("skill", "2"))
    reltol = settings.pop("reltol", "0.0001")
    wired = settings.pop("circuit", "1") == "1"
    reach = int(settings.pop("reach", "300"))
    reflex = settings.pop("reflex", "0") == "1"
    dodge = settings.pop("dodge", "1") == "1"
    lives = int(settings.pop("lives", "1"))
    # (dish=1: a culture turns him where he walks, steer.py's, trained
    # there first for `train` minutes of its time; then it learns no more.)
    dish = None
    if settings.pop("dish", "0") == "1":
        import steer
        dish_seed = int(settings.pop("dish_seed", "1"))
        dish = steer.Steer(dish_seed, 1.0, graded=settings.pop("graded", "0") == "1",
                           turn=int(settings.pop("turn", "5")), rate=float(settings.pop("rate", "40")),
                           base_tau=float(settings.pop("base", "120")))
        rows = dish.train(float(settings.pop("train", "5")), dish_seed)
        dish.learn(False)
        print("the dish trained: within 15 degrees of the way, by minute, "
              + " ".join(f"{a:.2f}" for a, _ in rows), flush=True)
    steered = settings.get("cells", "0") == "2"
    if steered:
        # (cells=2: those pairs in the circuit simulator, steer.py's Wired:
        # a circuit of its own beside the maze's.)
        import steer
        settings.pop("cells")
        dish = steer.Wired(int(settings.pop("dish_seed", "1")), 1.0, turn=int(settings.pop("turn", "5")),
                           sigma=float(settings.pop("spread", "0.05")), tag=settings.get("tag", ""),
                           pairs=int(settings.pop("pairs", "8")))
    if settings.pop("cells", "0") == "1":
        # (cells=1: RRAM cell pairs turn him, steer.py's Cells: as they
        # come, and learning in the game from its first tic.)
        import steer
        dish = steer.Cells(int(settings.pop("dish_seed", "1")), 1.0, turn=int(settings.pop("turn", "5")),
                           sigma=float(settings.pop("spread", "0.05")), stuck=int(settings.pop("stuck", "0")))
    wide = [0, 0]
    by_time = []
    slow = [float(v) for v in settings.pop("slow", "15,30").split(",")]
    own_sight = settings.pop("sight", "game") == "own"
    name = f"doom_e1m{number}" + settings.pop("tag", "")
    level = doom_map.Level(settings.pop("wad", doom_map.WAD), f"E1M{number}")
    grid = doom_map.Grid(level, tile)
    open_, edges = grid.open_, grid.edges
    index = {p: k for k, p in enumerate(open_)}
    next_to = {p: [] for p in open_}
    for a, b in edges:
        next_to[a].append(b)
        next_to[b].append(a)
    print(f"E1M{number}: {len(open_)} tiles of {tile} units, {len(edges)} edges; "
          f"the exit's switch {tile_far(grid)} tiles from the start", flush=True)

    folder = os.path.join(common.RUN, name)
    os.makedirs(folder, exist_ok=True)
    circuit = None
    maze_file = os.path.join(folder, "maze.txt")
    with open(maze_file, "w") as file:
        file.write(grid.maze_text())
    # (The edges by their numbers in the circuit.)
    maze.game_rows(f"file:{maze_file}")
    edge_number = {}
    for k, (a, b) in enumerate(maze.edges(open_)):
        edge_number[(a, b)] = edge_number[(b, a)] = k
    lock = {}
    for (a, b), what in grid.locked.items():
        lock[edge_number[(a, b)]] = what
    if wired:
        # The circuit: the maze of the grid, every tile with its source.
        stop = (waves + 2) * maze.PERIOD
        subprocess.run([sys.executable, os.path.join(ANALOG, "maze.py"), repr(stop), name,
                        f"maze=file:{maze_file}", "game=1", f"fear={int(monsters)}",
                        *(f"{k}={v}" for k, v in settings.items())],
                       check=True, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, os.path.join(ANALOG, "prepare.py"), name],
                       check=True, stdout=subprocess.DEVNULL)
        os.remove(os.path.join(ANALOG, "circuits", name + ".cir"))
        rows, _ = maze.game_rows(f"file:{maze_file}")
        assert maze.tiles(rows)[0] == open_ and set(maze.edges(open_)) == set(edges)
        with open(os.path.join(common.CIRCUITS, name, "circuit.net")) as file:
            net = file.read()
        words = game_check.game_text(net, rows, open_[0], [], 1, set(), 0.0, 0).split()
        words[13] = "1"
        for file_name, text in (("circuit.net", net), ("game.txt", " ".join(words) + "\n"),
                                ("run.txt", f"3 1 0 {reltol} 0.000001 1e-12 1000000 0.0 0.0 0\n")):
            with open(os.path.join(folder, file_name), "w") as file:
                file.write(text)
        circuit = subprocess.Popen([steer._program[0] if steered else common.build()], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   text=True, cwd=folder)
    program = pilot()
    game = subprocess.Popen([program, str(number), str(skill), "0" if monsters else "1"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                            cwd=os.path.join(DOOM, "wad"))

    def where():
        """Where the game says he is: x, y, the angle in degrees, his
        health; and whether the level is left."""
        mobs.clear()
        flying.clear()
        while True:
            word = game.stdout.readline().split()
            if not word:
                return None, False
            if word[0] == "at":
                break
            if word[0] == "s":
                known.add(open_[int(word[1])])
                continue
            if word[0] == "p":
                flying.append(tuple(int(w) / 65536 for w in word[2:6]))
                continue
            mobs[int(word[1])] = (int(word[3]) / 65536, int(word[4]) / 65536, int(word[2]), int(word[5]))
        bullets[0] = int(word[8])
        if int(word[9]) < alive[0] and shot[0] in foes:
            # (One fewer alive: the one he shot at.)
            del foes[shot[0]]
        alive[0] = int(word[9])
        for bit, what in ((1, "blue"), (2, "yellow"), (4, "red"), (8, "blue"), (16, "yellow"), (32, "red")):
            if int(word[7]) & bit and what not in has:
                has.add(what)
                print(f"tic {word[1]}: he has the {what} key", flush=True)
        return (int(word[2]) / 65536, int(word[3]) / 65536, int(word[4]) * 360 / 2 ** 32,
                int(word[5])), word[6] == "1"

    known, opened, fed, cut = set(), set(), set(), set(open_)
    at = [None, None]
    lit = set()
    # The monsters alive (the game's), by their numbers; those he has in
    # mind (where last seen, when, the tile), those he sees now; the
    # tiles the second layer is fed at; each tile's way by that layer;
    # whether he is frightened; his bullets.
    mobs, foes, sighted, scared, fear_to = {}, {}, set(), set(), {}
    alert, bullets, alive, shot = [False], [0], [0], [None]
    busy = [False]
    # (What flies that he sees: where, and how far a tic.)
    flying = []

    def spot(here, tic):
        """The monsters he sees from where he is are in his mind, for
        MIND tics: those the game says nothing hides from him (its own
        sight) that are in his view, or next to him."""
        x, y, angle, _ = here
        sighted.clear()
        for k, (mx, my, _kind, _health) in mobs.items():
            off = (math.degrees(math.atan2(my - y, mx - x)) - angle + 180) % 360 - 180
            far = math.hypot(mx - x, my - y)
            if (abs(off) <= 45 and far <= 2048) or far <= 2 * tile:
                c = grid.cell(mx, my)
                if c not in known:
                    near = [(c[0] + dc, c[1] + dr) for dc in (-1, 0, 1) for dr in (-1, 0, 1)]
                    near = [p for p in near if p in known and
                            math.hypot(grid.centre(p)[0] - mx, grid.centre(p)[1] - my) <= 1.5 * tile]
                    c = min(near, key=lambda p: math.hypot(grid.centre(p)[0] - mx,
                                                           grid.centre(p)[1] - my)) if near else None
                foes[k] = (mx, my, tic, c)
                sighted.add(k)
        for k in [k for k in foes if tic - foes[k][2] > MIND]:
            del foes[k]
    # What he has (keys, switches pressed); the edges found shut though
    # the map has them; those the circuit has cut; the tiles no wave came to.
    has, blocked, severed, quiet = set(), set(), set(), set()
    said = {}
    # (The exit seen but no wave from it at his tile: what he had then,
    # and where the monsters in his mind were, whose tiles are held.
    # Until that is another, the edge of what he has seen is fed again.)
    unreached = [None]

    def free(p, n):
        """Whether he gets from a tile to the one next to it now."""
        e = edge_number[(p, n)]
        return e not in blocked and (e not in lock or lock[e] in has)

    def wanted():
        """The keys and switches he has seen and not yet got."""
        return [item for item in grid.pickups if item[1] in known and item[0] not in has]

    def look(here):
        if not own_sight:
            return
        unknown = [p for p in open_ if p not in known]
        known.update(grid.seen(here[0], here[1], here[2], unknown, opened))

    def tell():
        """The tiles seen and those at the edge, to the circuit: what is
        another than it has."""
        state = (frozenset(has), len(opened), len(blocked), frozenset(f[3] for f in foes.values()))
        if grid.goal in known and unreached[0] != state:
            edge = {grid.goal}
        elif grid.goal in known and wanted():
            # (The exit seen and not reached: for what opens doors first.)
            edge = {item[1] for item in wanted()}
        else:
            edge = {p for p in known if any(n not in known and free(p, n) for n in next_to[p])}
            edge.update(item[1] for item in wanted())
        if alert[0] and circuit and busy[0]:
            # (Frightened, and shooting or after a monster, he goes by
            # the second layer alone: the first is fed nothing, and has
            # no wave. Not where he has none to shoot at and one in sight
            # that he gave up: he goes on his way then.)
            edge = set()
        # (Held: what he has not seen, and where a monster is, but his own tile.)
        scare = {f[3] for f in foes.values() if f[3]}
        want = (set(open_) - known) | (scare - {at[0]})
        lines = [f"held {index[p]} {int(p in want)}" for p in sorted(cut ^ want)]
        cut.clear()
        cut.update(want)
        if monsters:
            lines += [f"dark {index[p]} {int(p not in known)}" for p in sorted(lit ^ known)]
            lines += [f"scare {index[p]} {int(p in scare)}" for p in sorted(scared ^ scare)]
        lit.clear()
        lit.update(known)
        scared.clear()
        scared.update(scare)
        lines += [f"dot {index[p]} {int(p in edge)}" for p in sorted(fed ^ edge)]
        shut = blocked | {e for e, what in lock.items() if what not in has}
        lines += [f"cut {e} {int(e in shut)}" for e in sorted(severed ^ shut)]
        severed.clear()
        severed.update(shut)
        fed.clear()
        fed.update(edge)
        return lines

    def send(lines):
        if circuit:
            circuit.stdin.write("\n".join(lines) + "\n")
            circuit.stdin.flush()

    def searched():
        """How far each tile seen is from a fed one, by a search; and,
        where there is no circuit, the ways that gives."""
        far, queue = {p: 0 for p in fed if p not in cut}, sorted(fed - cut)
        if not circuit:
            said.clear()
            # (The second layer: from the monsters' tiles over all he has seen.)
            fear_to.clear()
            fright, fqueue = {p: 0 for p in scared}, sorted(scared)
            while fqueue:
                p = fqueue.pop(0)
                for n in next_to[p]:
                    if n in known and n not in fright and free(p, n):
                        fright[n] = fright[p] + 1
                        fear_to[n] = p
                        fqueue.append(n)
            alert[0] = fright.get(at[0], NEAR + 1) <= NEAR
        while queue:
            p = queue.pop(0)
            for n in next_to[p]:
                if n not in cut and n not in far and free(p, n):
                    far[n] = far[p] + 1
                    if not circuit:
                        said[n] = p
                    queue.append(n)
        if not circuit:
            quiet.clear()
            quiet.update(known - set(far))
        return far

    for life in range(lives):
        if life:
            # Another life: the game anew, he at its start with nothing;
            # what he has seen of the level, and the cells, as they were.
            game = subprocess.Popen([program, str(number), str(skill), "0" if monsters else "1"],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                    cwd=os.path.join(DOOM, "wad"))
            for thing in (opened, has, foes, sighted, mobs, fear_to):
                thing.clear()
            unreached[0] = None
            alert[0] = False
        at[0] = at[1] = None
        # (The tiles' places, for the game to say which he sees; none: this
        # program's own sight, `sight=own`.)
        # (A tile: its place, or one of four a little off it, as a place on
        # a line of the map is in no room the game can tell.)
        game.stdin.write("".join(f"place {index[p]} {round(grid.centre(p)[0]) + dx} {round(grid.centre(p)[1]) + dy}\n"
                                 for p in (() if own_sight else open_)
                                 for dx, dy in ((0, 0), (12, 12), (-12, 12), (12, -12), (-12, -12))) + "go\n")
        game.stdin.flush()
        here, _ = where()
        look(here)
        spot(here, 0)
        # (All cut and none fed to begin with, then what he sees.)
        first = [f"held {k} 1" for k in range(len(open_))] + [f"dot {k} 0" for k in range(len(open_))]
        if monsters:
            # (The second layer: all dark, and its wave no further than a
            # little past where it frightens.)
            first += [f"dark {k} 1" for k in range(len(open_))]
            first += [f"near 0 {round((game_check.FIRST + (NEAR + 4) * game_check.HOP) * 1e6)}"]
        if life == 0:
            send(first + tell() + ([f"at {index[grid.start]} {reach}"] if reach else []) + ["go"])
            pending = True
        else:
            # (A wave only where the circuit is to be another than it was
            # left: a lock he has no key for now.)
            lines = tell()
            pending = bool(lines) or not circuit
            if pending:
                send(lines + ([f"at {index[grid.start]} {reach}"] if reach else []) + ["go"])
        commands = []
        log = open(os.path.join(folder, f"log{life + 1 if life else ''}.txt"), "w")
        # What replay.ent of examples/doom/cells shows beside the game: the
        # tiles, then for each reading a line `r <tic> <his tile> <a wave
        # ran: 1> <the tile the cells say, -1 none> <frightened: 1>
        # <waves so far>`, `k` and the tiles seen for the first time, `f`
        # and the tiles fed, `x` and the monsters' tiles in his mind, and
        # with the steering cells `p` and how many of each row's pairs
        # say left.
        record = open(os.path.join(folder, f"record{life + 1 if life else ''}.txt"), "w")
        record.write(f"doom-cells 1\nmap {number} {skill} {int(monsters)} {tics} {len(open_)} "
                     f"{index[grid.start]} {index[grid.goal]}\n")
        for p in open_:
            centre = grid.centre(p)
            record.write(f"{centre[0]:.0f} {centre[1]:.0f}\n")
        recorded = set()
        began = time.time()
        still = pressed = 0
        tally = {"nearer": 0, "other": 0, "none": 0}
        shots = dodged = 0
        vain = {}
        fails = {}
        stray = 0
        dead = False
        kills = alive[0]
        ran = 0
        back, retreat, tries = None, 0, 0
        done = False
        wave = 0
        while wave < waves and not done and not dead:
            # A wave: what the cells say now.
            far = searched()
            ran += int(pending)
            waved = pending
            while circuit and pending:
                word = circuit.stdout.readline().split()
                if not word:
                    print("the circuit ended")
                    sys.exit(1)
                if word[0] == "says":
                    said[open_[int(word[1])]] = open_[int(word[2])] if int(word[2]) >= 0 else None
                    (quiet.add if word[2] == "-3" else quiet.discard)(open_[int(word[1])])
                if word[0] == "fear":
                    fear_to[open_[int(word[1])]] = open_[int(word[2])] if int(word[2]) >= 0 else None
                if word[0] == "feared":
                    # (Frightened: the second layer's wave at his tile within
                    # NEAR tiles' time of its pulse.)
                    alert[0] = 0 <= float(word[1]) <= (game_check.FIRST + NEAR * game_check.HOP) * 1e6
                if word[0] == "wave":
                    break
            wave += 1
            # (His tile's way against the search's: a step nearer a fed tile,
            # another way, or none said where the search has one.)
            mine = at[0] or grid.cell(here[0], here[1])
            if fed == {grid.goal} and mine in quiet and mine != grid.goal:
                unreached[0] = (frozenset(has), len(opened), len(blocked), frozenset(f[3] for f in foes.values()))
                print(f"wave {wave}: the exit is seen, but no wave from it comes to him", flush=True)
            if far.get(mine, 0) > 0:
                to = said.get(mine)
                kind = "none" if to is None else "nearer" if far.get(to, 1e9) == far[mine] - 1 else "other"
                tally[kind] += 1
            for _ in range(tics):
                x, y, angle, _health = here
                # (His tile: the one he was at until he is in the square of
                # the one he goes to, as the way between two may lead over a
                # third's; or has been in another's for a while.)
                mine = grid.cell(x, y)
                if mine not in known:
                    mine = min(known, key=lambda p: (grid.centre(p)[0] - x) ** 2 + (grid.centre(p)[1] - y) ** 2)
                stray = stray + 1 if mine != at[0] else 0
                if mine == at[1] or at[0] is None or stray > 20:
                    at[0], stray = mine, 0
                mine = at[0]
                to = said.get(mine)
                target, use = None, False
                item = ([item for item in wanted() if item[1] == mine] or [None])[0]
                if mine == grid.goal:
                    # (At the switch: towards it, and pressed.)
                    target = grid.switch
                    use = True
                elif item:
                    # (At a key: over it. At a switch: towards it, and pressed.)
                    target, use = item[2], item[3]
                elif to is not None and to in known:
                    target = grid.towards(x, y, mine, to) if mine in next_to[to] else grid.centre(to)
                else:
                    # (At the edge with nothing said: the tile not yet seen
                    # next to him, which a door hides.)
                    hidden = [n for n in next_to[mine] if n not in known and free(mine, n)]
                    if hidden:
                        to = hidden[0]
                        target = grid.centre(to)
                at[1] = to
                if back is not None:
                    # (Stuck: to the middle of his tile first.)
                    target, use = grid.centre(back), False
                    if math.hypot(target[0] - x, target[1] - y) < 8 or mine != back:
                        back = None
                forward = side = turn = buttons = 0
                walk = None
                if target:
                    off = (math.degrees(math.atan2(target[1] - y, target[0] - x)) - angle + 180) % 360 - 180
                    turn = max(-12, min(12, round(off / 360 * 256)))
                    walk = off
                    far = math.hypot(target[0] - x, target[1] - y)
                    forward = 0 if use and far < 40 else 50 if abs(off) < 20 else 25 if abs(off) < 60 else 0
                    if dish and forward:
                        # (The dish turns slowly: he walks only once it has him about there.)
                        forward = 50 if abs(off) < slow[0] else 25 if abs(off) < slow[1] else 0
                    # (A switch is pressed from near it.)
                    use = use and far < 60
                    door, door_far = grid.door_between(x, y, target[0], target[1], opened)
                    if door >= 0 and door_far < 56 and abs(off) < 20 and \
                            level.lock.get(door, "") in has | {""}:
                        use = True
                        opened.add(door)
                    if use and abs(off) < 20 and pressed == 0:
                        buttons |= BT_USE
                        if item and item[3]:
                            # (The switch pressed: its doors open.)
                            has.add(item[0])
                            opened.update(d for d, what in level.lock.items() if what == item[0])
                            print(f"tic {len(commands)}: he pressed {item[0]}", flush=True)
                # A monster in sight, and he frightened (or it stands where
                # he does not walk, or always with `reflex`): turned to and
                # shot; of several the one most the way the second layer
                # says. Frightened with none in sight: that way, slowly.
                foe = None
                fear = fear_to.get(mine)
                if len(commands) % tics == 0:
                    busy[0] = False
                # (Not one he has shot at six times for nothing, for a while;
                # and none without bullets.)
                targets = [k for k in sighted if (alert[0] or reflex or foes[k][3] is None) and
                           bullets[0] > 0 and (vain.get(k, (0, 0, -1000))[2] + 350 < len(commands) or
                                               math.hypot(mobs[k][0] - x, mobs[k][1] - y) < 200)]
                if targets and alert[0] and fear:
                    way = math.atan2(grid.centre(fear)[1] - y, grid.centre(fear)[0] - x)
                    foe = min(targets, key=lambda k: abs((math.atan2(mobs[k][1] - y, mobs[k][0] - x) - way +
                                                          math.pi) % (2 * math.pi) - math.pi))
                elif targets:
                    foe = min(targets, key=lambda k: math.hypot(mobs[k][0] - x, mobs[k][1] - y))
                if foe is not None:
                    busy[0] = True
                    walk = None
                    mx, my = mobs[foe][:2]
                    off = (math.degrees(math.atan2(my - y, mx - x)) - angle + 180) % 360 - 180
                    far = math.hypot(mx - x, my - y)
                    turn = max(-12, min(12, round(off / 360 * 256)))
                    forward = buttons = 0
                    if abs(off) < max(1.5, math.degrees(math.atan2(14, far))) and \
                            (far < 300 or len(commands) % 12 == 0):
                        buttons = BT_ATTACK
                        shots += 1
                        shot[0] = foe
                        health, count, _ = vain.get(foe, (mobs[foe][3], 0, -1000))
                        count = count + 1 if mobs[foe][3] >= health else 0
                        vain[foe] = (mobs[foe][3], 0, len(commands)) if count == 6 else \
                            (mobs[foe][3], count, -1000)
                elif alert[0] and fear and not sighted:
                    busy[0] = True
                    goal = grid.centre(fear)
                    off = (math.degrees(math.atan2(goal[1] - y, goal[0] - x)) - angle + 180) % 360 - 180
                    turn = max(-12, min(12, round(off / 360 * 256)))
                    forward, buttons = (25 if abs(off) < 30 else 0), 0
                    walk = off
                # (Not getting on: a door shut again, perhaps.)
                if still > 12 and pressed == 0:
                    buttons |= BT_USE
                # (A press, then none for a while: a door pressed again as it
                # opens shuts.)
                pressed = (pressed + 1) % WAIT if (buttons & BT_USE or pressed) else 0
                # A fireball he sees that would come within 44 of him in the
                # next 50 tics: a step aside, across its way, to the side he
                # is on of it already, where he can stand there (else the
                # other). The host's reflex, as the aiming is; he goes on
                # turning and shooting meanwhile.
                for fx, fy, vx, vy in flying if dodge else ():
                    speed = vx * vx + vy * vy
                    if speed == 0:
                        continue
                    when = ((x - fx) * vx + (y - fy) * vy) / speed
                    cross = vx * (y - fy) - vy * (x - fx)
                    if 0 < when < 50 and abs(cross) / math.sqrt(speed) < 44:
                        length = math.sqrt(speed)
                        nx, ny = -vy / length, vx / length
                        if cross < 0:
                            nx, ny = -nx, -ny
                        for way in (1, -1):
                            if level.stands(np.array([x + way * nx * 40]), np.array([y + way * ny * 40]))[0]:
                                ahead = math.radians(angle)
                                forward = round(50 * way * (nx * math.cos(ahead) + ny * math.sin(ahead)))
                                side = round(40 * way * (nx * math.sin(ahead) - ny * math.cos(ahead)))
                                dodged += 1
                                break
                        break
                if retreat:
                    # (Stuck: some steps back first, every other time to a side
                    # as well; from a stand he does not get past some corners
                    # that he does with a run.)
                    retreat -= 1
                    forward, side = -50, (0, 40, -40)[tries % 3]
                    buttons = 0
                if dish:
                    # (Its time goes on while he aims, which is the host's.)
                    said_turn = dish.tic(walk or 0.0)
                    if walk is not None:
                        turn = said_turn
                        wide[0] += 1
                        wide[1] += abs(walk) < 15
                        by_time.append(abs(walk) < 15)
                commands.append((forward, side, turn, buttons))
                game.stdin.write(f"{forward} {side} {turn} {buttons}\n")
                game.stdin.flush()
                now, done = where()
                if now is None:
                    print("the game ended")
                    sys.exit(1)
                moved = math.hypot(now[0] - x, now[1] - y)
                still = still + 1 if forward > 0 and moved < 2 else 0
                if still == 25:
                    still, tries = 0, tries + 1
                    if tries % 2:
                        back = mine
                    else:
                        retreat = 10
                    # (Again and again at the same edge: it is shut to him,
                    # whatever the map says, and is cut.)
                    if to in next_to.get(mine, ()):
                        e = edge_number[(mine, to)]
                        fails[e] = fails.get(e, 0) + 1
                        if fails[e] == 8:
                            blocked.add(e)
                            print(f"tic {len(commands)}: no way from {mine} to {to}", flush=True)
                here = now
                look(here)
                spot(here, len(commands))
                if here[3] == 0:
                    dead = True
                    print(f"tic {len(commands)}: he died", flush=True)
                    break
                if done:
                    break
            mine = at[0]
            to = said.get(mine)
            log.write(f"{len(commands)} {here[0]:.0f} {here[1]:.0f} {here[2]:.0f} {mine[0]} {mine[1]} "
                      f"{to[0] if to else -1} {to[1] if to else -1} {len(known)} {len(fed)}\n")
            log.flush()
            record.write(f"r {len(commands)} {index[mine]} {int(waved)} {index[to] if to else -1} "
                         f"{int(alert[0])} {ran}\n")
            record.write("k " + " ".join(str(index[p]) for p in sorted(known - recorded)) + "\n")
            recorded |= known
            record.write("f " + " ".join(str(index[p]) for p in sorted(fed)) + "\n")
            record.write("x " + " ".join(str(index[f[3]]) for f in foes.values() if f[3] in index) + "\n")
            if steered:
                record.write("p " + " ".join(
                    str(sum(a < b for a, b in dish.z[r * dish.n:(r + 1) * dish.n])) for r in range(8)) + "\n")
            record.flush()
            if wave % 25 == 0:
                print(f"wave {wave}: tic {len(commands)}, at ({here[0]:.0f}, {here[1]:.0f}), "
                      f"{len(known)} of {len(open_)} tiles known, {len(fed)} fed, "
                      f"{time.time() - began:.0f} s", flush=True)
            # (A wave only where what he knows is another than at the last:
            # else the cells keep the ways they have, and he reads those.)
            lines = tell()
            # (Or where no wave came to the tile he is at now.)
            # (And every time while he has a monster in mind: he moves.)
            pending = bool(lines) or not circuit or at[0] in quiet or bool(foes)
            if pending and reach and not done:
                # (The wave no further than to him: `reach` microseconds
                # after his tile has fired the tiles still at rest are held.)
                lines.append(f"at {index[at[0]]} {reach}")
            if done and life + 1 < lives:
                # (At the exit, and to live again: one whole wave from
                # it, that every tile he has seen keeps the way there.)
                send(lines + [f"at {index[grid.goal]} 20000000", "go"])
                ran += 1
                while circuit:
                    word = circuit.stdout.readline().split()
                    if not word or word[0] == "wave":
                        break
                    if word[0] == "says":
                        said[open_[int(word[1])]] = open_[int(word[2])] if int(word[2]) >= 0 else None
                        (quiet.add if word[2] == "-3" else quiet.discard)(open_[int(word[1])])
            elif done or pending:
                send(lines + ["end" if done else "go"])
        last = life + 1 == lives or not done
        for process in ((circuit, game) if circuit and last else (game,)):
            try:
                process.stdin.write("end\n")
                process.stdin.close()
            except (BrokenPipeError, ValueError):
                pass
        summary = []
        if circuit and last:
            summary = [line for line in circuit.stdout.read().splitlines() if line.startswith("way 3")]
            circuit.wait()
        game.wait()
        if last:
            os.remove(program)
            if steered:
                dish.close()
        # The game as a demo: Doom 1.9, this skill, episode 1, the map, one player.
        demo = bytes([109, skill, 1, number, 0, 0, 0, 0 if monsters else 1, 0, 1, 0, 0, 0])
        for forward, side, turn, buttons in commands:
            demo += bytes([forward & 255, side & 255, turn & 255, buttons])
        record.write(f"end {len(commands)} {int(done)}\n")
        record.close()
        with open(os.path.join(folder, f"demo{life + 1 if life else ''}.lmp"), "wb") as file:
            file.write(demo + bytes([128]))
        print("\n".join(summary))
        print(f"E1M{number}{f', life {life + 1}' if lives > 1 else ''}: {ran} waves in {wave} readings, {len(commands)} tics ({len(commands) / 35:.1f} s of the game), "
              f"{len(known)} of {len(open_)} tiles seen, {time.time() - began:.0f} s; at his tile the "
              f"cells said a step nearer a fed tile {tally['nearer']} times, another way "
              f"{tally['other']}, none {tally['none']}; "
              f"{'the exit reached' if done else 'he died' if dead else 'the exit not reached'}"
              + (f"; health {here[3]}, {shots} shots ({bullets[0]} bullets left), "
                 f"{kills - alive[0]} of {kills} monsters dead, {dodged} tics stepping aside" if monsters else "")
              + (f"; turned by the {'cells' if hasattr(dish, 'z') else 'dish'}, within 15 degrees of his way "
                 f"{wide[1]} of {wide[0]} tics (of the first 100 {sum(by_time[:100])}, of the next 100 "
                 f"{sum(by_time[100:200])})" if dish else "")
              + (f"; {dish.turned_round} pairs turned round, {dish.periods} periods of the steering circuit"
                 if steered else ""),
              flush=True)
        if not done:
            break
    sys.exit(0 if done else 1)


def tile_far(grid):
    far, queue = {grid.start: 0}, [grid.start]
    while queue:
        p = queue.pop(0)
        for a, b in grid.edges:
            n = b if a == p else a if b == p else None
            if n and n not in far:
                far[n] = far[p] + 1
                queue.append(n)
    return far.get(grid.goal)


if __name__ == "__main__":
    main()
