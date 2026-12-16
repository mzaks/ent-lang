#!/usr/bin/env python3
"""That the Python environment (hall_env.py) is the warehouse and nothing
else: small halls, a line for each thing looked at, and `ok` at the end
or a word of what was not.

  env.py [<warehouse program>]

1. With no orders a hall says the program's digest (where the program is
   given: `tools/ent build examples/warehouse/warehouse.ent`).
2. A policy twice on a seed says the same digest, and not the seed's own.
3. The orders of a run, written down and given again to a new hall, say
   the same digest.
4. A world saved on the way and loaded into another hall goes on to the
   same digest; and the program goes on from that file too.
5. Halls stepped at once on threads say what each says alone.
"""
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import hall_env  # noqa: E402

ROBOTS, FRAMES, EVERY, SEED = 300, 400, 8, 5


def played(policy, seed=SEED, record=None, robots=ROBOTS):
    hall = hall_env.Hall(robots=robots, seed=seed)
    for _ in range(0, FRAMES, EVERY):
        hall.order[:] = policy(hall)
        if record is not None:
            record.append(hall.order.copy())
        hall.step(EVERY)
    return hall


def program_digest(program, *settings):
    out = subprocess.run([program, *settings, "say=0"], capture_output=True,
                         text=True).stdout
    return int(re.search(r"digest (\d+)", out).group(1))


def main():
    program = sys.argv[1] if len(sys.argv) > 1 else None
    wrong = []

    def look(name, good, said):
        print(f"{name}: {said}" + ("" if good else "   WRONG"))
        if not good:
            wrong.append(name)

    plain = played(hall_env.seeded)
    if program:
        theirs = program_digest(program, f"robots={ROBOTS}", f"seed={SEED}",
                                f"frames={FRAMES}")
        look("no orders", plain.digest == theirs,
             f"digest {plain.digest}, the program's {theirs}")
    else:
        print(f"no orders: digest {plain.digest} (no program to compare with)")

    orders = []
    one = played(hall_env.least_loaded, record=orders)
    two = played(hall_env.least_loaded)
    look("a policy twice", one.digest == two.digest != plain.digest,
         f"digest {one.digest} and {two.digest}; {one.brought} brought, "
         f"{plain.brought} with no orders")

    # (The network ppo.py trained draws its choices: by the hall's seed
    # and frame, so its game is the same twice too.)
    model = os.path.join(os.path.dirname(hall_env.__file__), "ppo.npz")
    if os.path.exists(model):
        import ppo
        a, b = played(ppo.Net(model)), played(ppo.Net(model))
        look("the network twice", a.digest == b.digest != plain.digest,
             f"digest {a.digest} and {b.digest}; {a.brought} brought")

    again = hall_env.Hall(robots=ROBOTS, seed=SEED)
    for order in orders:
        again.order[:] = order
        again.step(EVERY)
    look("its orders given again", again.digest == one.digest,
         f"digest {again.digest}")

    with tempfile.TemporaryDirectory() as folder:
        half = hall_env.Hall(robots=ROBOTS, seed=SEED)
        hall_env.run(half, hall_env.least_loaded, FRAMES // 2, EVERY)
        path = os.path.join(folder, f"{FRAMES // 2}.sav")
        saved = half.save(path)
        other = hall_env.Hall(robots=ROBOTS, seed=SEED + 1)
        loaded = other.load(path)
        hall_env.run(other, hall_env.least_loaded, FRAMES // 2, EVERY)
        look("saved and loaded", saved and loaded and other.digest == one.digest,
             f"digest {other.digest} at frame {other.tick}")
        if program:
            # (The program gives no orders: each robot keeps its last.)
            hall_env.run(half, lambda hall: hall.order, FRAMES // 2, EVERY)
            theirs = program_digest(program, f"from={FRAMES // 2}",
                                    f"folder={folder}", f"frames={FRAMES}")
            look("the program from that file", theirs == half.digest,
                 f"digest {theirs}, the hall's with its orders left {half.digest}")

    seeds = range(1, 9)
    alone = [played(hall_env.seeded, seed=s, robots=200).digest for s in seeds]
    halls = hall_env.Halls(seeds=seeds, robots=200, threads=4)
    for _ in range(0, FRAMES, EVERY):
        halls.step(EVERY)
    look("eight halls at once", [h.digest for h in halls] == alone,
         f"{sum(a == h.digest for a, h in zip(alone, halls))} of 8 as alone")

    print("ok" if not wrong else "not: " + ", ".join(wrong))
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
