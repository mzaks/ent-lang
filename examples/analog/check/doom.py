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

  examples/analog/check/doom.py [map=1] [tile=64] [tics=4] [waves=700]
      [monsters=0] [skill=2] [reltol=r] [sigma=s] [seed=n] [tag=t] [circuit=1]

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
BT_USE = 2
# The tics between two presses of `use`.
WAIT = 70


def pilot():
    """The game a tic at a time (examples/doom/check/pilot.ent), built."""
    program = os.path.join(DOOM, "run", "pilot")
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
    if wired:
        # The circuit: the maze of the grid, every tile with its source.
        maze_file = os.path.join(folder, "maze.txt")
        with open(maze_file, "w") as file:
            file.write(grid.maze_text())
        stop = (waves + 2) * maze.PERIOD
        subprocess.run([sys.executable, os.path.join(ANALOG, "maze.py"), repr(stop), name,
                        f"maze=file:{maze_file}", "game=1", "fear=0",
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
        circuit = subprocess.Popen([common.build()], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   text=True, cwd=folder)
    game = subprocess.Popen([pilot(), str(number), str(skill), "0" if monsters else "1"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                            cwd=os.path.join(DOOM, "wad"))

    def where():
        """Where the game says he is: x, y, the angle in degrees, his
        health; and whether the level is left."""
        word = game.stdout.readline().split()
        if not word:
            return None, False
        return (int(word[2]) / 65536, int(word[3]) / 65536, int(word[4]) * 360 / 2 ** 32,
                int(word[5])), word[6] == "1"

    known, opened, fed, cut = set(), set(), set(), set(open_)
    said = {}

    def look(here):
        unknown = [p for p in open_ if p not in known]
        known.update(grid.seen(here[0], here[1], here[2], unknown, opened))

    def tell():
        """The tiles seen and those at the edge, to the circuit: what is
        another than it has."""
        if grid.goal in known:
            edge = {grid.goal}
        else:
            edge = {p for p in known if any(n not in known for n in next_to[p])}
        lines = [f"held {index[p]} 0" for p in sorted(cut & known)]
        lines += [f"dot {index[p]} {int(p in edge)}" for p in sorted(fed ^ edge)]
        cut.difference_update(known)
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
        far, queue = {p: 0 for p in fed}, sorted(fed)
        if not circuit:
            said.clear()
        while queue:
            p = queue.pop(0)
            for n in next_to[p]:
                if n in known and n not in far:
                    far[n] = far[p] + 1
                    if not circuit:
                        said[n] = p
                    queue.append(n)
        return far

    here, _ = where()
    look(here)
    # (All cut and none fed to begin with, then what he sees.)
    first = [f"held {k} 1" for k in range(len(open_))] + [f"dot {k} 0" for k in range(len(open_))]
    send(first + tell() + ["go"])
    commands = []
    log = open(os.path.join(folder, "log.txt"), "w")
    began = time.time()
    still = pressed = 0
    tally = {"nearer": 0, "other": 0, "none": 0}
    back = None
    done = False
    wave = 0
    while wave < waves and not done:
        # A wave: what the cells say now.
        far = searched()
        while circuit:
            word = circuit.stdout.readline().split()
            if not word:
                print("the circuit ended")
                sys.exit(1)
            if word[0] == "says":
                said[open_[int(word[1])]] = open_[int(word[2])] if int(word[2]) >= 0 else None
            if word[0] == "wave":
                break
        wave += 1
        # (His tile's way against the search's: a step nearer a fed tile,
        # another way, or none said where the search has one.)
        mine = grid.cell(here[0], here[1])
        if far.get(mine, 0) > 0:
            to = said.get(mine)
            kind = "none" if to is None else "nearer" if far.get(to, 1e9) == far[mine] - 1 else "other"
            tally[kind] += 1
        for _ in range(tics):
            x, y, angle, _health = here
            mine = grid.cell(x, y)
            if mine not in known:
                mine = min(known, key=lambda p: (grid.centre(p)[0] - x) ** 2 + (grid.centre(p)[1] - y) ** 2)
            to = said.get(mine)
            target, use = None, False
            if mine == grid.goal:
                # (At the switch: towards it, and pressed.)
                target = grid.switch
                use = True
            elif to is not None and to in known:
                target = grid.towards(x, y, mine, to) if mine in next_to[to] else grid.centre(to)
            else:
                # (At the edge with nothing said: the tile not yet seen
                # next to him, which a door hides.)
                hidden = [n for n in next_to[mine] if n not in known]
                if hidden:
                    target = grid.centre(hidden[0])
            if back is not None:
                # (Stuck: to the middle of his tile first.)
                target, use = grid.centre(back), False
                if math.hypot(target[0] - x, target[1] - y) < 8 or mine != back:
                    back = None
            forward = turn = buttons = 0
            if target:
                off = (math.degrees(math.atan2(target[1] - y, target[0] - x)) - angle + 180) % 360 - 180
                turn = max(-12, min(12, round(off / 360 * 256)))
                far = math.hypot(target[0] - x, target[1] - y)
                forward = 0 if use and far < 40 else 50 if abs(off) < 20 else 25 if abs(off) < 60 else 0
                door, door_far = grid.door_between(x, y, target[0], target[1], opened)
                if door >= 0 and door_far < 56 and abs(off) < 20:
                    use = True
                    opened.add(door)
                if use and abs(off) < 20 and pressed == 0:
                    buttons |= BT_USE
            # (Not getting on: a door shut again, perhaps.)
            if still > 12 and pressed == 0:
                buttons |= BT_USE
            # (A press, then none for a while: a door pressed again as it
            # opens shuts.)
            pressed = (pressed + 1) % WAIT if (buttons & BT_USE or pressed) else 0
            commands.append((forward, 0, turn, buttons))
            game.stdin.write(f"{forward} 0 {turn} {buttons}\n")
            game.stdin.flush()
            now, done = where()
            if now is None:
                print("the game ended")
                sys.exit(1)
            moved = math.hypot(now[0] - x, now[1] - y)
            still = still + 1 if forward and moved < 2 else 0
            if still == 25:
                back, still = mine, 0
            here = now
            look(here)
            if done:
                break
        mine = grid.cell(here[0], here[1])
        to = said.get(mine)
        log.write(f"{len(commands)} {here[0]:.0f} {here[1]:.0f} {here[2]:.0f} {mine[0]} {mine[1]} "
                  f"{to[0] if to else -1} {to[1] if to else -1} {len(known)} {len(fed)}\n")
        log.flush()
        if wave % 25 == 0:
            print(f"wave {wave}: tic {len(commands)}, at ({here[0]:.0f}, {here[1]:.0f}), "
                  f"{len(known)} of {len(open_)} tiles known, {len(fed)} fed, "
                  f"{time.time() - began:.0f} s", flush=True)
        send(tell() + ["end" if done else "go"])
    for process in (circuit, game) if circuit else (game,):
        try:
            process.stdin.write("end\n")
            process.stdin.close()
        except (BrokenPipeError, ValueError):
            pass
    summary = []
    if circuit:
        summary = [line for line in circuit.stdout.read().splitlines() if line.startswith("way 3")]
        circuit.wait()
    game.wait()
    # The game as a demo: Doom 1.9, this skill, episode 1, the map, one player.
    demo = bytes([109, skill, 1, number, 0, 0, 0, 0 if monsters else 1, 0, 1, 0, 0, 0])
    for forward, side, turn, buttons in commands:
        demo += bytes([forward & 255, side & 255, turn & 255, buttons])
    with open(os.path.join(folder, "demo.lmp"), "wb") as file:
        file.write(demo + bytes([128]))
    print("\n".join(summary))
    print(f"E1M{number}: {wave} waves, {len(commands)} tics ({len(commands) / 35:.1f} s of the game), "
          f"{len(known)} of {len(open_)} tiles seen, {time.time() - began:.0f} s; at his tile the "
          f"cells said a step nearer a fed tile {tally['nearer']} times, another way "
          f"{tally['other']}, none {tally['none']}; "
          f"{'the exit reached' if done else 'the exit not reached'}")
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
