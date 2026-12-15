#!/usr/bin/env python3
"""Runs the warehouse for many seeds, side by side, and says in which a
robot got stuck (waited for a tile for `patience` frames) and from which
frame: the search for a failure that only some seeds have.

  sweep.py <warehouse program> <first seed> <how many> [name=number ...]

What follows the count is given to every run as it is (robots=, frames=,
ring=, patience=: see warehouse.ent). A line for each seed that got
stuck, and at the end how many did. A stuck seed is run again the same
way with `seed=<it>`: it does the same, frame for frame.
"""
import concurrent.futures
import os
import re
import subprocess
import sys


def run(program, seed, settings):
    out = subprocess.run([program, f"seed={seed}", "say=0", *settings],
                         capture_output=True, text=True).stdout
    stuck = re.search(r"stuck: (\d+) robots, the first at frame (\d+)", out)
    digest = re.search(r"digest (\d+)", out)
    return (seed, digest.group(1) if digest else "?",
            (int(stuck.group(1)), int(stuck.group(2))) if stuck else None)


def main():
    program, first, many = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    settings = sys.argv[4:]
    workers = max((os.cpu_count() or 2) - 2, 1)
    found = 0
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for seed, digest, stuck in pool.map(
                lambda seed: run(program, seed, settings),
                range(first, first + many)):
            if stuck:
                found += 1
                print(f"seed {seed}: {stuck[0]} robots stuck, the first at "
                      f"frame {stuck[1]} (digest {digest})", flush=True)
    print(f"{found} of {many} seeds stuck ({' '.join(settings) or 'as it is'})")


if __name__ == "__main__":
    main()
