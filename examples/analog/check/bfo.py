#!/usr/bin/env python3
"""The BiFeO3 memristor is the paper's (models/bfo.va).

  examples/analog/prepare.py memristor_bfo
  examples/analog/check/bfo.py

circuits/memristor_bfo.cir is the sweep of Yarragolla et al. (Scientific
Reports 12, 20490, 2022): 0 to 8.5 V to 0 to -8.5 V to 0 in 8 s. The
model's current at ten places of the sweep is held against the current
read off that paper's figure 4a (its first cycle, by eye from a
logarithmic axis: good to a factor of 2), to be within a factor of 5;
and the loop against what the device is said to do: at 3 V the current
on the way down is at least 300 times that on the way up (it has
switched), and at 8.5 V it is at least 100 times that at -8.5 V (it
rectifies). check/spice.py holds the same waves against ngspice's of
the model's Verilog-A.
"""
import sys

import common

# The time in the sweep, and the current of the paper's figure 4a there.
PAPER = [(0.70, 1e-9), (2.00, 6e-5), (2.59, 3e-5), (3.29, 5e-6), (3.76, 4e-7),
         (4.24, -2e-9), (4.70, -1e-8), (5.41, -3e-8), (6.00, -7e-8), (7.30, -7e-9)]


def main():
    program = common.build()
    waves, said = common.run(program, "memristor_bfo", 0, most=1000000, reltol=1e-5)
    if not waves:
        sys.exit(f"memristor_bfo did not run ({said})")
    times = [w[0] for w in waves]

    def at(t):
        k = min(range(len(times)), key=lambda j: abs(times[j] - t))
        # (the source's current is the device's the other way)
        return waves[k][1], -waves[k][2]

    wrong = 0
    for t, paper in PAPER:
        v, i = at(t)
        ratio = i / paper
        ok = 0.2 <= ratio <= 5.0
        wrong += not ok
        print(f"  {t:5.2f} s {v:+6.2f} V: {i:+.3g} A, the paper's {paper:+.0e} A"
              f" ({ratio:.2f} of it){'' if ok else '  NOT within a factor of 5'}")
    up, down = at(0.70)[1], at(3.29)[1]
    plus, minus = at(2.00)[1], at(6.00)[1]
    print(f"  at 3 V: {down / up:.0f} times the current on the way down; "
          f"at 8.5 V {abs(plus / minus):.0f} times that at -8.5 V")
    if down / up < 300 or abs(plus / minus) < 100:
        wrong += 1
        print("  NOT a loop that switches and rectifies")
    print("memristor_bfo: " + ("the paper's loop" if not wrong else f"{wrong} NOT as the paper"))
    sys.exit(1 if wrong else 0)


main()
