#!/usr/bin/env python3
"""Goes back in a run of the warehouse that got stuck to the frame where
it began: finds the ring of robots that wait for one another at the end,
then the first frame at which every robot of it stood where it stands in
the ring, and shows the floor the frame before and at that frame.

  when.py <warehouse program> <folder> [name=number ...]

The settings are a run's (seed=, robots=, frames=, ring=: warehouse.ent).
The run is done once, saving its world every 1000 frames in <folder>
(made if it is not there; `keep=` says another number); any frame is
then the nearest world saved before it and the frames from there, which
are the same as the run's.
"""
import os
import sys

import hall


def main():
    program, folder, settings = sys.argv[1], sys.argv[2], sys.argv[3:]
    keep = 1000
    for setting in settings:
        if setting.startswith("keep="):
            keep = int(setting[5:])
    settings = [s for s in settings if not s.startswith("keep=")]
    os.makedirs(folder, exist_ok=True)
    end = hall.run(program, *settings, f"folder={folder}", f"keep={keep}",
                   "say=0", "dump=1")
    print(f"{end.robots_count} robots, seed {end.seed}, rings of up to "
          f"{end.ring}, {end.frames} frames: digest {end.digest}")
    if not end.stuck:
        print("nobody got stuck")
        return
    print(f"{end.stuck[0]} robots stuck at the end, the first at frame "
          f"{end.stuck[1]}")
    # (A ring short enough to go round may be there for a while too,
    # where one of it has broken down: not what stands for good.)
    found = [ring for ring in hall.rings(end) if len(ring) > end.ring]
    if not found:
        print(f"no ring of more than {end.ring} robots at the end")
        return

    def frame(f):
        """The run at frame f, from the nearest world saved before it."""
        saved = f // keep * keep
        start = [f"from={saved}"] if saved > 0 else list(settings)
        return hall.run(program, *start, f"folder={folder}", f"frames={f}",
                        "say=0", "dump=1")

    for ring in found:
        places = {r["n"]: (r["x"], r["y"]) for r in ring}

        def closed(f):
            robots = frame(f).robots
            return all((robots[n]["x"], robots[n]["y"]) == place
                       for n, place in places.items())

        # (Once they all stand there they stay: the first such frame.)
        low, high = 0, end.frames
        while low + 1 < high:
            middle = (low + high) // 2
            if closed(middle):
                high = middle
            else:
                low = middle
        before, at = frame(high - 1), frame(high)
        last = [n for n, place in places.items()
                if (before.robots[n]["x"], before.robots[n]["y"]) != place]
        print(f"\na ring of {len(ring)} robots, closed at frame {high} by "
              f"robot {', '.join(str(n) for n in last)} "
              f"(rings of up to {end.ring} go round; this one stands)")
        print(f"frame {high - 1}:")
        print(hall.picture(before, [before.robots[n] for n in places]))
        print(f"frame {high}:")
        print(hall.picture(at, [at.robots[n] for n in places]))


if __name__ == "__main__":
    main()
