#!/usr/bin/env python3
"""Seeds played under the policies, from Python on the library
(hall_env.py): does a policy keep the halls that got stuck going, and
does it get halls stuck that were not?

  aws/policies.py [stuck=file ...] [first=N count=N] [policies=a,b,...]
                  [out=file] [workers=N] [robots= frames= ring= every=]

`stuck=` names seeds files (lines `seed digest stuck first`, as
check/sweep.py writes them): their seeds that got stuck are played.
`first=` and `count=` play a stretch of seeds. The policies: `seed` (the
seed's own choice, no orders: what the sweep ran, and it must say the
sweep's digest), `least` (the least loaded station), `weights` (the four
of weights.txt), `ppo` (the network of ppo.npz); all four where nothing
is said. 1,000 robots, 20,000 frames, rings of up to 44, orders every 8
frames, as the sweep, where nothing is said.

A game a process's thread, `workers` side by side. `out=` gets a line a
game as it is done, `seed policy digest brought stuck first`, and a run
started again passes over what the file has. At the end, for each
policy: how many seeds, how many of them with a robot stuck, what they
brought on average.

The network's choices come of sums a processor's library is free to do
in its own order, so its games' digests may differ between machines;
the other three's do not.
"""
import multiprocessing
import os
import sys
import time

# (A game is one thread's: numpy's and the library's own threads, a set
# for each of the processes, only get in one another's way.)
for threads in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "ENT_THREADS"):
    os.environ.setdefault(threads, "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

NAMES = ("seed", "least", "weights", "ppo")
_made = {}


def policy(name):
    import hall_env
    if name not in _made:
        if name == "seed":
            _made[name] = hall_env.seeded
        elif name == "least":
            _made[name] = hall_env.least_loaded
        elif name == "weights":
            import policy as policies
            _made[name] = hall_env.Scored(policies.read_weights(
                os.path.join(HERE, "..", "weights.txt")))
        else:
            import ppo
            _made[name] = ppo.Net(os.path.join(HERE, "..", "ppo.npz"))
    return _made[name]


def game(job):
    seed, name, given = job
    import hall_env
    hall = hall_env.Hall(robots=given["robots"], seed=seed, ring=given["ring"])
    hall_env.run(hall, policy(name), given["frames"], given["every"])
    line = (seed, name, hall.digest, hall.brought, hall.stuck,
            hall.since if hall.stuck else -1)
    hall.close()
    return line


def main():
    given = {"robots": 1000, "frames": 20000, "ring": 44, "every": 8,
             "first": 0, "count": 0,
             "workers": max((os.cpu_count() or 2) - 2, 1)}
    stuck, names, out = [], list(NAMES), None
    for setting in sys.argv[1:]:
        name, _, value = setting.partition("=")
        if name == "stuck":
            stuck.append(value)
        elif name == "policies":
            names = value.split(",")
        elif name == "out":
            out = value
        elif name in given:
            given[name] = int(value)
        else:
            raise SystemExit(f"{name}: not something to give (see the top "
                             f"of policies.py)")
    if set(names) - set(NAMES):
        raise SystemExit(f"policies are of {', '.join(NAMES)}")
    seeds, theirs = [], {}
    for path in stuck:
        with open(path) as file:
            for line in file:
                seed, digest, robots, _ = line.split()
                if robots != "0":
                    seeds.append(int(seed))
                    theirs[int(seed)] = digest
    seeds += range(given["first"], given["first"] + given["count"])
    seeds = sorted(set(seeds))

    lines = {}
    if out and os.path.exists(out):
        with open(out) as file:
            for line in file:
                seed, name, digest, brought, robots, first = line.split()
                lines[int(seed), name] = (digest, int(brought), int(robots), int(first))
    jobs = [(seed, name, given) for seed in seeds for name in names
            if (seed, name) not in lines]
    file = open(out, "a") if out else None
    began = time.time()
    # (The library is loaded in each process: before any, so that it is
    # built once.)
    import hall_env
    hall_env.load_library()
    with multiprocessing.Pool(given["workers"]) as pool:
        for seed, name, digest, brought, robots, first in pool.imap_unordered(
                game, jobs, chunksize=1):
            lines[seed, name] = (str(digest), brought, robots, first)
            if file:
                file.write(f"{seed} {name} {digest} {brought} {robots} {first}\n")
                file.flush()
    took = time.time() - began
    print(f"{len(seeds)} seeds, {given['robots']} robots, {given['frames']} "
          f"frames, rings of up to {given['ring']}; {len(jobs)} games in "
          f"{took:.0f} s on {given['workers']} workers")
    for name in names:
        mine = [lines[seed, name] for seed in seeds if (seed, name) in lines]
        if not mine:
            continue
        bad = sum(robots > 0 for _, _, robots, _ in mine)
        print(f"  {name:<8s} {len(mine):7d} seeds, {bad:6d} with a robot stuck, "
              f"{sum(b for _, b, _, _ in mine) / len(mine):10.1f} brought on average")
    if "seed" in names and theirs:
        other = [seed for seed in seeds if seed in theirs
                 and lines[seed, "seed"][0] != theirs[seed]]
        print(f"  the seed's own choice says the sweep's digest in "
              f"{len(theirs) - len(other)} of {len(theirs)}"
              + (f"; not in {other[:10]}" if other else ""))


if __name__ == "__main__":
    main()
