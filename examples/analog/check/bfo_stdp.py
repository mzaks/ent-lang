#!/usr/bin/env python3
"""The BiFeO3 memristor under one pair of spikes (models/bfo.va).

  examples/analog/check/bfo_stdp.py

The experiment of Du et al., "Single pairing spike-timing dependent
plasticity in BiFeO3 memristors with a time window of 25 ms to 125 us",
Frontiers in Neuroscience 9, 227 (2015), on the model, which was fitted
to sweeps of seconds (Yarragolla et al. 2022) and to nothing of this.

A writing pulse of 100 ms puts the device into its high resistance
(-8 V) or its low one (+8 V). Then a presynaptic and a postsynaptic
spike, both on the top electrode, the second `dt` after the first: a
spike is a rectangle of 3 V for tp and then 3 V the other way falling
off with tau = 2.5 tp (the presynaptic one -3 V first, the postsynaptic
one +3 V first), so with the postsynaptic one tp late its rectangle
meets the other's fall: +6 V. After 10 s the current is read at +2 V.
What is read off the paper's figure 4, at dt of 1, 2, 3, 5 and 10 tp:
from the high resistance the current read is more by (I - I_HRS) / I,
from the low one less by (I - I_LRS) / I_LRS, in percent (WINDOW below).
The model's state law was fitted to these among others (models/bfo.va
says to what), so this holds the simulator to its model's fit, not the
model to something it has not seen: each of the 40 to be within 25
points of the figure's.
"""
import math
import os
import shutil
import subprocess
import sys

import common

SOURCES = os.path.join(common.ROOT, "build", "analog", "sources")
VP, VW, VR = 3.0, 8.0, 2.0
MULT = (1, 2, 3, 5, 10)
WINDOW = {10e-3: ([100, 85, 52, 27, 22], [-100, -95, -85, -62, -38]),
          1e-3: ([95, 68, 23, 11, 4], [-98, -80, -62, -42, -30]),
          500e-6: ([95, 75, 40, 10, 0], [-90, -65, -50, -38, -28]),
          50e-6: ([82, 50, 27, 5, 0], [-75, -55, -35, -20, -10])}
WRITE, REST, WAIT, READ = 0.1, 1.0, 10.0, 0.1


def spike(first, tp, t):
    """A spike begun at 0: `first` volts for tp, then -first falling off."""
    if t < 0:
        return 0.0
    if t < tp:
        return first
    return -first * math.exp(-(t - tp) / (2.5 * tp))


def wave(write, tp, dt):
    """The voltage on the top electrode: its corners as (time, volts).
    `dt` None: no spikes (what the state written reads)."""
    edge = tp / 50
    points = [(0.0, 0.0), (edge, write), (WRITE, write), (WRITE + edge, 0.0)]
    begin = WRITE + REST
    end = begin
    if dt is not None:
        late = abs(dt)
        pre0, post0 = (begin, begin + late) if dt > 0 else (begin + late, begin)
        end = begin + late + tp + 20 * tp
        times = set()
        for start in (pre0, post0):
            for t in (start, start + edge, start + tp, start + tp + edge):
                times.add(t)
            for k in range(1, 121):
                times.add(start + tp + edge + 20 * tp * k / 120)
        for t in sorted(times):
            if t <= end:
                # (the edges a fiftieth of tp long)
                def soft(start, first):
                    x = t - start
                    if 0 <= x < edge:
                        return first * x / edge
                    if tp <= x < tp + edge:
                        return first + (-2 * first) * (x - tp) / edge
                    return spike(first, tp, x)
                points.append((t, soft(pre0, -VP) + soft(post0, VP)))
        points.append((end + edge, 0.0))
    read = end + WAIT
    points += [(read, 0.0), (read + edge, VR), (read + READ, VR), (read + READ + edge, 0.0)]
    return points, read + READ / 2, read + READ + 2 * edge


def read_current(program, name, write, tp, dt):
    points, when, stop = wave(write, tp, dt)
    os.makedirs(SOURCES, exist_ok=True)
    path = os.path.join(SOURCES, name + ".cir")
    with open(path, "w") as file:
        file.write(f"A BiFeO3 memristor written, a pair of spikes {dt} s apart, read\n")
        file.write("V1 top 0 PWL(" + " ".join(f"{t!r} {v!r}" for t, v in points) + ")\n")
        file.write("X1 top 0 bfo\n")
        file.write(f".tran {tp / 5!r} {stop!r}\n.print tran v(top) i(V1)\n.end\n")
    subprocess.run([sys.executable, os.path.join(common.ANALOG, "prepare.py"), name],
                   check=True, capture_output=True)
    waves, said = common.run(program, name, 0, most=1000000, reltol=1e-4)
    # (Not left among the circuits check/spice.py goes through: ngspice's
    # values there are taken in a straight line between its time points,
    # which on these ramps of 2 tp, the current growing as the voltage's
    # exponential, is 3 % off what ngspice has with steps of microseconds.)
    shutil.rmtree(os.path.join(common.CIRCUITS, name), ignore_errors=True)
    os.remove(path)
    if not waves:
        sys.exit(f"{name} did not run ({said})")
    k = min(range(len(waves)), key=lambda j: abs(waves[j][0] - when))
    return -waves[k][2]


def main():
    program = common.build()
    hrs = read_current(program, "bfo_stdp_hrs", -VW, 0.01, None)
    lrs = read_current(program, "bfo_stdp_lrs", VW, 0.01, None)
    print(f"read at {VR} V, {WAIT} s after: written by -{VW} V {hrs:.3g} A, by +{VW} V {lrs:.3g} A "
          f"({lrs / hrs:.1f} times; the paper's device 180 times)")
    worst = 0.0
    for tp, (ltp, ltd) in WINDOW.items():
        up, down = [], []
        for n, more, less in zip(MULT, ltp, ltd):
            i = read_current(program, "bfo_stdp_run", -VW, tp, n * tp)
            x = 100 * (i - hrs) / i
            worst = max(worst, abs(x - more))
            up.append(f"{n} tp {x:.0f} ({more})")
            i = read_current(program, "bfo_stdp_run", VW, tp, -n * tp)
            x = 100 * (i - lrs) / lrs
            worst = max(worst, abs(x - less))
            down.append(f"{n} tp {x:.0f} ({less})")
        print(f"tp {tp:g} s: from the high resistance more by, % (the paper's), dt = " + ", ".join(up))
        print(f"            from the low one less by, dt = -" + ", ".join(down))
    print(f"bfo_stdp: at most {worst:.0f} points from the paper's" + ("" if worst <= 25 else "  NOT within 25"))
    sys.exit(0 if worst <= 25 else 1)


main()
