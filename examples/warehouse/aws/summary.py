#!/usr/bin/env python3
"""What a sweep found: in how many seeds a robot was stuck at the end,
with the range the rate lies in 19 times of 20 (Wilson's), when the
first robot stood, and how many robots stood in the end; and in how
many a robot was stuck for a time (it wanted a tile for `patience`
frames) and none was at the end.

  aws/summary.py <seeds file> ...     (lines `seed digest stuck first`)
"""
import math
import sys


def main():
    seeds = {}
    for path in sys.argv[1:]:
        with open(path) as file:
            for line in file:
                seed, _, stuck, first = line.split()
                seeds[int(seed)] = (int(stuck), int(first))
    n = len(seeds)
    bad = sorted((first, seed, stuck) for seed, (stuck, first) in seeds.items() if stuck)
    free = sorted(seed for seed, (stuck, first) in seeds.items()
                  if not stuck and first >= 0)
    k = len(bad)
    print(f"{n} seeds, {k} with a robot stuck at the end")
    if free:
        print(f"and {len(free)} where a robot was stuck for a time and none "
              f"at the end: " + " ".join(str(seed) for seed in free[:30])
              + (" ..." if len(free) > 30 else ""))
    if not n:
        return
    z = 1.96
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    low, high = max(mid - half, 0), mid + half
    if k:
        print(f"one in {n / k:.0f} (between one in {1 / high:.0f} and one in "
              f"{1 / low:.0f})" if low > 0 else f"one in {n / k:.0f}")
    else:
        print(f"fewer than one in {1 / high:.0f}")
    if not k:
        return
    firsts = [first for first, _, _ in bad]
    at = lambda q: firsts[min(int(q * k), k - 1)]
    print(f"the first robot stuck at frame: earliest {firsts[0]}, a quarter "
          f"by {at(0.25)}, half by {at(0.5)}, three quarters by {at(0.75)}, "
          f"latest {firsts[-1]}")
    step = 2000
    for start in range(0, max(firsts) + 1, step):
        count = sum(start <= f < start + step for f in firsts)
        print(f"  {start:6d} to {start + step - 1:6d}: {count:5d} {'#' * min(count, 60)}")
    robots = sorted(stuck for _, _, stuck in bad)
    print(f"robots stuck at the end: least {robots[0]}, half of the seeds "
          f"up to {robots[k // 2]}, most {robots[-1]}")
    print("seeds:", " ".join(str(seed) for _, seed, _ in bad[:40])
          + (" ..." if k > 40 else ""))


if __name__ == "__main__":
    main()
