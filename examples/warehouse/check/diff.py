#!/usr/bin/env python3
"""Two runs of the warehouse that differ in one thing: the first frame
at which they are not the same, and the robots that differ there.

  diff.py <warehouse program> [name=number ...] -- [name=number ...]

Before the `--` a run's settings (seed=, robots=, frames=, ring=:
warehouse.ent), after it what the other run has otherwise. Both say the
hash of every frame; at the first frame whose hashes differ both are run
again to that frame, and their robots compared.
"""
import sys

import hall


def main():
    program = sys.argv[1]
    split = sys.argv.index("--")
    one, other = sys.argv[2:split], sys.argv[2:split] + sys.argv[split + 1:]
    a = hall.run(program, *one, "say=1")
    b = hall.run(program, *other, "say=1")
    print(f"one:   {' '.join(one)}: digest {a.digest}")
    print(f"other: {' '.join(sys.argv[split + 1:])}: digest {b.digest}")
    differ = [f for f in sorted(a.hashes)
              if f in b.hashes and a.hashes[f] != b.hashes[f]]
    if not differ:
        print(f"the same for {min(len(a.hashes), len(b.hashes))} frames")
        return
    first = differ[0]
    print(f"the same for {first - 1} frames; they differ from frame {first}")
    a = hall.run(program, *one, f"frames={first}", "say=0", "dump=1")
    b = hall.run(program, *other, f"frames={first}", "say=0", "dump=1")
    changed = []
    for n in sorted(a.robots):
        # (What a robot is headed for is not of the hash: made from the
        # rest.)
        fields = [name for name in hall.FIELDS if name not in ("want", "heading")
                  and a.robots[n][name] != b.robots[n][name]]
        if fields:
            changed.append((n, fields))
    print(f"{len(changed)} robots differ at frame {first}:")
    for n, fields in changed[:12]:
        what = ", ".join(f"{name} {a.robots[n][name]} | {b.robots[n][name]}"
                         for name in fields)
        print(f"  robot {n}: {what}")
    if len(changed) > 12:
        print(f"  and {len(changed) - 12} more")
    robots = [n for n, _ in changed]
    print("one:")
    print(hall.picture(a, [a.robots[n] for n in robots]))
    print("other:")
    print(hall.picture(b, [b.robots[n] for n in robots]))


if __name__ == "__main__":
    main()
