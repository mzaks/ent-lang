#!/usr/bin/env python3
"""Runs the warehouse for many seeds, side by side, and says in which a
robot got stuck (waited for a tile for `patience` frames) and from which
frame: the search for a failure that only some seeds have.

  sweep.py <warehouse program> <first seed> <how many> [name=number ...]

What follows the count is given to every run as it is (robots=, frames=,
ring=, patience=: see warehouse.ent). A line for each seed that got
stuck, and at the end how many did. A stuck seed is run again the same
way with `seed=<it>`: it does the same, frame for frame.

Two things are the sweep's own: `out=file` writes a line for every seed
to the file as it is done, `seed digest stuck first` (how many robots
stuck and the first one's frame; `0 -1` where none), and passes over the
seeds the file has already, so a sweep that was stopped goes on where
it was; `workers=N` is how many run side by side (this machine's
threads but two where nothing is said). With `out=` the end also says
how long it took.
"""
import concurrent.futures
import os
import re
import subprocess
import sys
import time


def run(program, seed, settings):
    out = subprocess.run([program, f"seed={seed}", "say=0", *settings],
                         capture_output=True, text=True).stdout
    stuck = re.search(r"stuck: (\d+) robots, the first at frame (\d+)", out)
    digest = re.search(r"digest (\d+)", out)
    return (seed, digest.group(1) if digest else "?",
            (int(stuck.group(1)), int(stuck.group(2))) if stuck else None)


def main():
    program, first, many = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    own = dict(a.split("=", 1) for a in sys.argv[4:]
               if a.startswith(("out=", "workers=")))
    settings = [a for a in sys.argv[4:] if not a.startswith(("out=", "workers="))]
    workers = int(own.get("workers", max((os.cpu_count() or 2) - 2, 1)))
    seeds = range(first, first + many)
    found = 0
    out = None
    if "out" in own:
        done = set()
        if os.path.exists(own["out"]):
            with open(own["out"]) as file:
                for line in file:
                    seed, _, stuck, _ = line.split()
                    done.add(int(seed))
                    found += stuck != "0"
        seeds = [seed for seed in seeds if seed not in done]
        out = open(own["out"], "a")
    began = time.time()
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for seed, digest, stuck in pool.map(
                lambda seed: run(program, seed, settings), seeds):
            if out:
                out.write(f"{seed} {digest} {stuck[0] if stuck else 0} "
                          f"{stuck[1] if stuck else -1}\n")
                out.flush()
            if stuck:
                found += 1
                print(f"seed {seed}: {stuck[0]} robots stuck, the first at "
                      f"frame {stuck[1]} (digest {digest})", flush=True)
    print(f"{found} of {many} seeds stuck ({' '.join(settings) or 'as it is'})")
    if out:
        took = time.time() - began
        print(f"{len(seeds)} seeds in {took:.0f} s on {workers} workers: "
              f"{len(seeds) / max(took, 1e-9):.1f} a second")


if __name__ == "__main__":
    main()
