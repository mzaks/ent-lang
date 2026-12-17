#!/usr/bin/env python3
"""Holds an instance's fetched results against this machine's.

  aws/compare.py <kind> [more seeds files ...]
                             (x86, arm, gpu, n0, ...: build/warehouse/aws/<kind>)

Every seed that both have (aws/laptop.txt, with the lines of the files
given, another machine's, and the instance's seeds-*.txt) must have the
same line: digest, robots stuck, the first one's frame.
And the hall of 100,000 robots must say the digest it says here, on one
thread, on all and on a GPU (BIG, from the README). Exits 1 where
anything differs.
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BIG = "7852331915912355428"


def lines(path):
    with open(path) as file:
        return {int(line.split()[0]): line.split()[1:] for line in file if line.strip()}


def main():
    kind = sys.argv[1]
    folder = os.path.join(HERE, "..", "..", "..", "build", "warehouse", "aws", kind)
    ours = lines(os.path.join(HERE, "laptop.txt"))
    for more in sys.argv[2:]:
        ours.update(lines(more))
    wrong = 0
    for path in sorted(glob.glob(os.path.join(folder, "seeds-*.txt"))):
        theirs = lines(path)
        both = sorted(set(ours) & set(theirs))
        other = [seed for seed in both if ours[seed] != theirs[seed]]
        wrong += len(other)
        print(f"{os.path.basename(path)}: {len(theirs)} seeds, {len(both)} "
              f"also here, {len(both) - len(other)} the same"
              + (f"; differ: {other[:10]}" if other else ""))
    big = os.path.join(folder, "big.txt")
    if os.path.exists(big):
        with open(big) as file:
            for line in file:
                same = BIG in line.split()
                wrong += not same
                print(f"100,000 robots, {line.strip()}: "
                      f"{'the same' if same else 'NOT ' + BIG}")
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
