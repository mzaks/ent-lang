#!/usr/bin/env python3
"""Policies for the warehouse (hall_env.py): which station a robot brings
its load to. Compared on seeds, and one learned.

  policy.py compare [name=number ...]
  policy.py learn [name=number ...]

`compare` plays every policy on the same seeds, all the halls at once on
this machine's threads, and says for each what was brought, on average
and in the worst seed, and in how many seeds a robot got stuck: the
seed's own choice (as with no host), the nearest station, the one with
the fewest robots on their way, and, where there is one, the learned
(`weights=file`, or weights.txt here).

`learn` looks for the weights of a `Scored` policy (four numbers: what a
station's distance, its load, those waiting for it and its side count)
by the cross-entropy method: each round so many weightings are drawn
around the best so far, each plays the round's seeds, and the best few
say where the next round draws. It writes the weights to weights.txt
(`weights=file` for another) and then compares on seeds it has not seen.

What both may be given, each `name=number`:

  robots=1000   a hall's
  frames=4000   a game's
  every=8       frames between a policy's orders
  seed=1        the first seed
  seeds=8       how many a policy plays (learn: a round's)
  ring=0        as warehouse.ent (0: 64)
  rounds=12  drawn=16  kept=4  rng=1    learn's: rounds, weightings a
                round, how many of them say the next, and its own seed
"""
import os
import sys

import numpy as np

import hall_env

HERE = os.path.dirname(os.path.abspath(__file__))


def nearest(hall):
    return hall_env.Scored((-1.0, 0.0, 0.0, 0.0))(hall)


def play(policies, seeds, given):
    """Each policy on each seed, all at once: brought[policy][seed], and
    stuck[policy][seed] (whether any robot was at the end)."""
    halls = hall_env.Halls(seeds=[s for _ in policies for s in seeds],
                           robots=given["robots"], ring=given["ring"])
    each = [p for p in policies for _ in seeds]
    for _ in range(0, given["frames"], given["every"]):
        for hall, policy in zip(halls, each):
            hall.order[:] = policy(hall)
        halls.step(given["every"])
    shape = (len(policies), len(seeds))
    brought = np.array([h.brought for h in halls]).reshape(shape)
    stuck = np.array([h.since >= 0 for h in halls]).reshape(shape)
    halls.close()
    return brought, stuck


def compare(named, seeds, given):
    brought, stuck = play([p for _, p in named], seeds, given)
    print(f"{given['robots']} robots, {given['frames']} frames, seeds "
          f"{seeds[0]} to {seeds[-1]}: brought on average, in the worst "
          f"seed, and seeds with a robot stuck")
    for (name, _), got, bad in zip(named, brought, stuck):
        print(f"  {name:<14s} {got.mean():10.1f} {got.min():8d} {bad.sum():4d}")
    return brought


def read_weights(path):
    with open(path) as file:
        return [float(v) for v in file.read().split()]


def learn(given, path):
    rng = np.random.default_rng(given["rng"])
    mean, spread = np.zeros(4), np.ones(4)
    seed = given["seed"]
    for round_ in range(given["rounds"]):
        drawn = mean + spread * rng.standard_normal((given["drawn"], 4))
        drawn[0] = mean
        seeds = list(range(seed, seed + given["seeds"]))
        seed += given["seeds"]
        brought, stuck = play([hall_env.Scored(w) for w in drawn], seeds, given)
        # (A seed with a robot stuck counts for nothing.)
        worth = np.where(stuck, 0, brought).mean(axis=1)
        best = np.argsort(-worth)[:given["kept"]]
        mean = drawn[best].mean(axis=0)
        spread = drawn[best].std(axis=0) + 0.05
        print(f"round {round_ + 1}: best {worth[best[0]]:.1f}, the mean's "
              f"{worth[0]:.1f}; weights "
              + " ".join(f"{w:.3f}" for w in mean), flush=True)
    with open(path, "w") as file:
        file.write(" ".join(f"{w:.6f}" for w in mean) + "\n")
    print(f"written to {path}")
    return seed


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    given = {"robots": 1000, "frames": 4000, "every": 8, "seed": 1,
             "seeds": 8, "ring": 0, "rounds": 12, "drawn": 16, "kept": 4,
             "rng": 1}
    path = os.path.join(HERE, "weights.txt")
    for setting in sys.argv[2:]:
        name, _, value = setting.partition("=")
        if name == "weights":
            path = value
        elif name in given:
            given[name] = int(value)
        else:
            raise SystemExit(f"{name}: not something to give (see the top "
                             f"of policy.py)")
    if what not in ("compare", "learn"):
        raise SystemExit(__doc__)
    first = given["seed"]
    if what == "learn":
        first = learn(given, path)
        print("on seeds it has not seen:")
    named = [("the seed's", hall_env.seeded), ("nearest", nearest),
             ("least loaded", hall_env.least_loaded)]
    if os.path.exists(path):
        named.append(("four weights", hall_env.Scored(read_weights(path))))
    # (The network ppo.py trained, where its file is.)
    model = os.path.join(HERE, "ppo.npz")
    if os.path.exists(model):
        import ppo
        named.append(("ppo", ppo.Net(model, given["every"])))
    compare(named, list(range(first, first + given["seeds"])), given)


if __name__ == "__main__":
    main()
