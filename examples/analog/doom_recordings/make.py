#!/usr/bin/env python3
"""The recordings doom_replay.ent shows, from runs of check/doom.py.

  examples/analog/doom_recordings/make.py <name> <run folder> [life] <<words

writes <name>.txt beside this file from the run's record.txt (record2.txt
for life 2: what he knew at each reading) and demo.lmp (what he did each
tic); the words, from standard input: the title's line, then lines that
begin with `a ` (what the run is) or `o ` (how it went).

A recording: a line `doom-cells 1`; its title; how many lines of words
follow, and those; record.txt's lines from its second on (check/doom.py
says what they are); then for each tic a line `c` and the demo's four
numbers (forward, to the side, the turn, the buttons).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    name, folder = sys.argv[1], sys.argv[2]
    life = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "1" else ""
    words = [line.rstrip("\n") for line in sys.stdin if line.strip()]
    with open(os.path.join(folder, f"record{life}.txt")) as file:
        record = file.read().splitlines()
    with open(os.path.join(folder, f"demo{life}.lmp"), "rb") as file:
        demo = file.read()
    assert record[0] == "doom-cells 1" and demo[-1] == 128
    lines = ["doom-cells 1", words[0], str(len(words) - 1)] + words[1:] + record[1:]
    for k in range(13, len(demo) - 1, 4):
        f, s, t, b = demo[k:k + 4]
        lines.append(f"c {f - 256 if f > 127 else f} {s - 256 if s > 127 else s} "
                     f"{t - 256 if t > 127 else t} {b}")
    with open(os.path.join(HERE, name + ".txt"), "w") as file:
        file.write("\n".join(lines) + "\n")
    print(f"{name}: {len(lines)} lines, {(len(demo) - 14) // 4} tics")


if __name__ == "__main__":
    main()
