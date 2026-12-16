#!/usr/bin/env python3
"""How much is there to bring that the policies do not? A game played
by looking ahead in the hall itself: every `every` frames the world is
saved and loaded into `tries` other halls, each given other stations
for the robots that are about to choose (the first the policy's own,
the others the policy's with some of them changed), each played `ahead`
frames on by the policy, and the game takes the orders of the one that
brought most (of several, the one with the fewest frames waited). So
the game knows what no policy can, what comes of a choice, as far as
`ahead` frames; what it brings more than the policy alone is something
a better policy might, and what it does not, nothing says is there.

  check/oracle.py [name=number ...]

  robots=1000  frames=4000  every=8  seed=201  seeds=4
  tries=16     ahead=400    change=0.3 (the part of the choosing robots
               given another station in a try)
  base=0       the policy: 0 the four weights (weights.txt), 1 the least
               loaded station
"""
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import hall_env  # noqa: E402
import policy as policies  # noqa: E402
import ppo  # noqa: E402

HERE = os.path.dirname(os.path.abspath(hall_env.__file__))


def game(seed, base, given, folder):
    every, tries, ahead = given["every"], given["tries"], given["ahead"]
    rng = np.random.default_rng(seed)
    main = hall_env.Hall(robots=given["robots"], seed=seed)
    forks = hall_env.Halls(count=tries, robots=given["robots"])
    path = os.path.join(folder, f"{seed}.sav")
    other = 0
    for _ in range(0, given["frames"], every):
        orders = base(main)
        who = ppo.near(main, every)
        if len(who):
            if not main.save(path):
                raise SystemExit("the world could not be saved")
            tried = []
            for k, fork in enumerate(forks):
                if not fork.load(path):
                    raise SystemExit("the world could not be loaded")
                order = orders.copy()
                if k:
                    changed = who[rng.random(len(who)) < given["change"]]
                    order[changed] = rng.integers(0, 4, len(changed))
                tried.append(order)
                fork.order[:] = order
            forks.step(every)
            for _ in range(every, ahead, every):
                for fork in forks:
                    fork.order[:] = base(fork)
                forks.step(every)
            worth = [(fork.brought, -int(fork.idle.sum())) for fork in forks]
            best = max(range(tries), key=lambda k: worth[k])
            other += best != 0
            orders = tried[best]
        main.order[:] = orders
        main.step(every)
    brought, stuck = main.brought, main.since >= 0
    main.close()
    forks.close()
    return brought, stuck, other


def main():
    given = {"robots": 1000, "frames": 4000, "every": 8, "seed": 201,
             "seeds": 4, "tries": 16, "ahead": 400, "base": 0}
    real = {"change": 0.3}
    for setting in sys.argv[1:]:
        name, _, value = setting.partition("=")
        if name in given:
            given[name] = int(value)
        elif name in real:
            real[name] = float(value)
        else:
            raise SystemExit(f"{name}: not something to give (see the top "
                             f"of oracle.py)")
    given.update(real)
    base = (hall_env.least_loaded if given["base"] else hall_env.Scored(
        policies.read_weights(os.path.join(HERE, "weights.txt"))))
    seeds = list(range(given["seed"], given["seed"] + given["seeds"]))
    print(f"{given['robots']} robots, {given['frames']} frames, {given['tries']} "
          f"tries of {given['ahead']} frames ahead, every {given['every']}:")
    began = time.time()
    total = alone_total = 0
    with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
        for seed in seeds:
            alone = hall_env.Hall(robots=given["robots"], seed=seed)
            hall_env.run(alone, base, given["frames"], given["every"])
            brought, stuck, other = game(seed, base, given, folder)
            total += brought
            alone_total += alone.brought
            print(f"  seed {seed}: {brought} brought looking ahead, "
                  f"{alone.brought} by the policy alone; another try than "
                  f"the policy's taken {other} times"
                  f"{', a robot stuck' if stuck else ''}; "
                  f"{time.time() - began:.0f} s", flush=True)
            alone.close()
    print(f"on average {total / len(seeds):.1f} looking ahead, "
          f"{alone_total / len(seeds):.1f} alone")


if __name__ == "__main__":
    main()
