#!/usr/bin/env python3
"""A dish that turns him: the cl_bridge culture (examples/cl_bridge, a
LIF model of a cortical culture on 64 electrodes, not a validated one)
between the way the cells say and the turn of his body.

As Pong's best setup there (game.c: the ball's place relative to the
paddle, the sensory rows on the side of the dish they want, each motor
region against its own background, the reward for each move):

  in    how far the way he is to go is off his heading, -90 to 90
        degrees in 8 rows, a stim on that row's electrode at RATE Hz
        (rows 0-3 on column 3, 4-7 on column 4);
  out   the spikes of column 2 against those of column 5, each less its
        own background of 2 s: more on the one, he turns one way at
        TURN demo units a tic, more on the other, the other way;
  learn every 100 ms, where his heading moved: nearer the way or not,
        less what was expected, as a pulse of dopamine on the reward or
        the punish channel (reward-modulated STDP, `gain` 0: none).

On its own it trains and tests a dish on a way that jumps to another
every few seconds, and prints how much of the time he is within 15
degrees of it and how often a move was towards it:

    python3 examples/analog/check/steer.py [minutes=10] [seed=1] [gain=1]

doom.py `dish=1` has such a dish turn him (trained here first for
`train` minutes of its time).

`cells=1`: RRAM cells in the dish's place (class Cells), a pair for each
of the 8 rows, read against each other as the maze's pairs are: the
lower resistance says the way to turn. They begin as they come (each
state at random), with no layout to tell them: every tic a move nearer
the way sets the cell of the side he turned and resets the other by one
pulse, a move away the other way round. This is the cell's read
equation (models/rram.va: i = I0 exp(-z gmax / g0) sinh(u / U0)) with a
pulse as a step of its state, not the circuit simulated: each cell's g0
its own (`sigma`), each pulse's step and each reading scattered. The
window is `window` seconds where it is given, not a minute.

`cells=2`: such cells in the circuit simulator (class Wired; the
model's hosted.ent): each cell (models/rram_rs.va, 500 Ohm within it,
the gate at 0.8 V, its g0, uth, emin and v0 its own by `sigma`) between
a pulsed voltage source of its own and ground, a period of 0.5 ms with
one pulse of 100 us. A tic is a period in which the row's two cells get
0.2 V and their currents are taken (the host compares them: the higher
says the way), and before it, where the pair is to be the other way
round, a period with 1.2 V on the one (its set) and -1.3 V on the other
(its reset). The cell sets and resets at once, not by steps, so what is
learnt by steps is in how many: a row has `pairs` pairs (8: 128 cells),
read at once, a side's currents added up; a move nearer his way turns
round one of the row's pairs that say the other side than he turned, a
move away one of those that say the side he turned. (With one pair a
row, turned round by each move away, the game's moves that only look
wrong, his way going to another tile as he walks, turned pairs round
170 times in E1M1 and he did not get through E1M2.) A move that took
his way across his heading tells nothing (he overshot) and is left out.
They begin with states at random.
"""
import ctypes
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "cl_bridge"))

TICK = 0.005                   # the dish's 5 steps of 1 ms
SENSORY = [3, 11, 19, 27, 36, 44, 52, 60]
REWARD, PUNISH = 28, 35
UP, DOWN = 2, 5                # the motor columns
MOTOR_TAU, BASE_TAU = 0.1, 2.0
DEAD_ZONE = 0.1
RPE_RATE = 0.05
MOVE_S = 0.1
RATE = 20.0                    # stims a second
TURN = 3                       # demo units a tic (1.4 degrees each), 35 tics a second
SPAN = 90.0                    # the rows' range, degrees either way


def wrap(a):
    return (a + 180) % 360 - 180


class Steer:
    def __init__(self, seed=1, gain=1.0, flip=False, graded=False, turn=TURN, rate=RATE,
                 tau=MOTOR_TAU, base_tau=BASE_TAU):
        self.frozen = False
        self.graded, self.turn, self.rate = graded, turn, rate
        import ent_dish
        lib = ctypes.CDLL(str(ent_dish.build_library()))
        lib.dish_params_size.restype = ctypes.c_int32
        lib.dish_create.restype = ctypes.c_void_p
        lib.dish_create.argtypes = [ctypes.c_void_p]
        lib.dish_params_set.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double]
        lib.dish_defaults.argtypes = [ctypes.c_void_p]
        lib.dish_stimulate.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_float]
        lib.dish_step.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.dish_step.restype = ctypes.c_int64
        lib.dish_spikes.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        lib.dish_spikes.restype = ctypes.c_int64
        lib.dish_set_reward_gain.argtypes = [ctypes.c_void_p, ctypes.c_float]
        params = ctypes.create_string_buffer(lib.dish_params_size())
        lib.dish_defaults(params)
        for name, value in (("seed", seed), ("axon", 0.11), ("hard", 1), ("modulated", 1),
                            ("reward_channel", REWARD), ("punish_channel", PUNISH),
                            ("reward_gain", gain), ("tau_elig", 200)):
            lib.dish_params_set(params, name.encode(), float(value))
        self.lib, self.dish = lib, lib.dish_create(params)
        self.channel, self.step = (ctypes.c_int32 * 4096)(), (ctypes.c_int32 * 4096)()
        # (flip: the rows the other way round, the wiring against him.)
        self.rows = SENSORY[::-1] if flip else SENSORY
        self.t = self.up = self.down = self.base_up = self.base_down = 0.0
        self.decay = math.exp(-TICK / tau)
        self.base_decay = math.exp(-TICK / base_tau)
        self.next_sense = 0.0
        self.judged_at, self.judged_off = 0.0, None
        self.expect = 0.5
        self.out = []
        self.owed = 0.0
        self.judged = self.towards = 0

    def learn(self, on):
        self.lib.dish_set_reward_gain(self.dish, 1.0 if on else 0.0)

    def freeze(self):
        """The regions' backgrounds stay as they are now."""
        self.frozen = True

    def tick(self, off):
        """5 ms of the dish with the way `off` degrees from his heading
        (more: to his left); says -1, 0 or 1: turn right, not, left."""
        for channel, amount in self.out:
            self.lib.dish_stimulate(self.dish, channel, amount)
        self.out = []
        if self.lib.dish_step(self.dish, 5) < 0:
            raise RuntimeError("the dish had no room for its spikes")
        up = down = 0
        while True:
            n = self.lib.dish_spikes(self.dish, self.channel, self.step, 4096)
            if n <= 0:
                break
            for i in range(n):
                column = self.channel[i] % 8
                up += column == UP
                down += column == DOWN
        self.up = self.decay * self.up + up
        self.down = self.decay * self.down + down
        if not self.frozen:
            self.base_up = self.base_decay * self.base_up + (1 - self.base_decay) * self.up
            self.base_down = self.base_decay * self.base_down + (1 - self.base_decay) * self.down
        gap = (self.up - self.base_up) - (self.down - self.base_down)
        big = max(self.up, self.down)
        way = 0.0
        if big > 0 and abs(gap) > DEAD_ZONE * big:
            # (graded: as much as the one leads; else all or nothing.)
            way = max(-1.0, min(1.0, gap / big)) if self.graded else (1.0 if gap > 0 else -1.0)
        if self.t >= self.next_sense:
            row = max(0, min(7, int((-off / SPAN + 1) * 4)))
            self.out.append((self.rows[row], 1.0))
            self.next_sense = self.t + 1 / self.rate
        self.t += TICK
        return way

    def judge(self, off):
        """Each MOVE_S: was his heading moved nearer the way? As dopamine."""
        if self.t < self.judged_at + MOVE_S - 1e-9:
            return
        if self.judged_off is not None and abs(wrap(off - self.judged_off)) > 1e-9 \
                and abs(abs(off) - abs(self.judged_off)) > 1e-9:
            got = 1.0 if abs(off) < abs(self.judged_off) else 0.0
            self.judged += 1
            self.towards += int(got)
            err = got - self.expect
            self.expect += RPE_RATE * err
            if err:
                self.out.append((REWARD if err > 0 else PUNISH, abs(err)))
        self.judged_at, self.judged_off = self.t, off

    def tic(self, off):
        """One tic of the game (1/35 s): the turn in demo units."""
        self.owed += 1 / 35 / TICK
        ways, n = 0.0, 0
        while self.owed >= 1:
            self.owed -= 1
            ways += self.tick(off)
            n += 1
        self.judge(off)
        if self.graded:
            return round(self.turn * ways / max(1, n))
        return self.turn * (1 if ways > 0 else -1 if ways < 0 else 0)

    def train(self, minutes, seed=1, span=SPAN, hold=(70, 175), window=60.0):
        """A way that jumps to another every 2 to 5 s; says the share of
        tics within 15 degrees of it and of moves towards it, by minute."""
        import random
        rng = random.Random(seed * 7919 + 1)
        heading, way, jump = 0.0, rng.uniform(-180, 180), 0
        rows, near, tics = [], 0, 0
        judged = towards = 0
        for n in range(int(minutes * 60 * 35)):
            if n >= jump:
                way = wrap(heading + rng.uniform(-span, span))
                jump = n + rng.randint(*hold)
            off = wrap(way - heading)
            turn = self.tic(off)
            # (He is judged before his new heading: the move of the last tic.)
            heading = wrap(heading + turn * 360 / 256)
            near += abs(off) < 15
            tics += 1
            if tics == round(window * 35):
                rows.append((near / tics, (self.towards - towards) / max(1, self.judged - judged)))
                near = tics = 0
                judged, towards = self.judged, self.towards
        return rows


class Cells:
    """A pair of RRAM cells a row in the dish's place (see above)."""
    GMAX, G0 = 1.8, 0.285      # models/rram.va
    ZMIN = 0.05

    def __init__(self, seed=1, gain=1.0, turn=5, sigma=0.05, step=0.02, scatter=0.3,
                 read=0.05, dead=0.0, stuck=0):
        import random
        self.rng = random.Random(seed * 104729 + 7)
        self.turn, self.step, self.scatter, self.read_noise, self.dead = turn, step, scatter, read, dead
        self.gain = gain
        # (z: 1 the high resistance, ZMIN the low; as they come.)
        self.z = [[self.rng.uniform(self.ZMIN, 1.0) for _ in range(2)] for _ in range(8)]
        self.g0 = [[self.G0 * (1 + self.rng.gauss(0, sigma)) for _ in range(2)] for _ in range(8)]
        # (stuck: that many cells that take no pulse.)
        cells = [(r, k) for r in range(8) for k in range(2)]
        self.stuck = set(self.rng.sample(cells, stuck))
        self.last = None
        self.judged = self.towards = 0
        self.pulses = 0

    def learn(self, on):
        self.gain = 1.0 if on else 0.0

    def freeze(self):
        pass

    def current(self, row, k):
        return math.exp(-self.z[row][k] * self.GMAX / self.g0[row][k]) \
            * (1 + self.rng.gauss(0, self.read_noise))

    def pulse(self, row, k, set_):
        if (row, k) in self.stuck:
            return
        step = self.step * math.exp(self.rng.gauss(0, self.scatter))
        z = self.z[row][k] + (-step if set_ else step)
        self.z[row][k] = max(self.ZMIN, min(1.0, z))
        self.pulses += 1

    def tic(self, off):
        # What the last turn did: nearer the way or not.
        if self.last is not None:
            row, side, was = self.last
            if abs(abs(off) - abs(was)) > 1e-9:
                good = abs(off) < abs(was)
                self.judged += 1
                self.towards += good
                if self.gain:
                    self.pulse(row, side if good else 1 - side, True)
                    self.pulse(row, 1 - side if good else side, False)
        row = max(0, min(7, int((-off / SPAN + 1) * 4)))
        left, right = self.current(row, 0), self.current(row, 1)
        if abs(left - right) <= self.dead * max(left, right):
            self.last = None
            return 0
        side = 0 if left > right else 1
        self.last = (row, side, off)
        return self.turn if side == 0 else -self.turn

    train = Steer.train


_program = [None]


class Wired:
    """The 16 cells in the circuit simulator (see above)."""
    READ, SET, RESET = 200, 1200, -1300    # millivolts
    PERIOD, PULSE, SAMPLE = 0.5e-3, 100e-6, 70e-6

    def __init__(self, seed=1, gain=1.0, turn=5, sigma=0.05, program=None, tag="", pairs=8):
        import random
        self.n = pairs
        import subprocess
        sys.path.insert(0, os.path.join(HERE, ".."))
        import axon
        import common
        rng = random.Random(seed * 104729 + 7)
        made = axon.Cells(rram=True, sigma=sigma, seed=seed)
        self.turn, self.gain = turn, gain
        name = f"steer_cells{tag}_{os.getpid()}"
        sources = os.path.join(common.ROOT, "build", "analog", "sources")
        os.makedirs(sources, exist_ok=True)
        lines = [f"Doom's steering: {16 * pairs} RRAM cells, {pairs} pairs a row, each on a source of its own"]
        self.rng = rng
        for k in range(16 * pairs):
            cell = made.memristor().replace("rram ", "rram_rs ", 1).replace(
                " w0=1", f" ug=0.8 rs=500 w0={rng.uniform(0.62, 0.94)!r}")
            lines.append(f"V{k} n{k} 0 PULSE(0 0 20u 1u 1u {self.PULSE!r} {self.PERIOD!r})")
            lines.append(f"X{k} n{k} 0 {cell}")
        lines += [".tran 10u 100000", ".end"]
        path = os.path.join(sources, name + ".cir")
        with open(path, "w") as file:
            file.write("\n".join(lines) + "\n")
        subprocess.run([sys.executable, os.path.join(HERE, "..", "prepare.py"), path], check=True,
                       stdout=subprocess.DEVNULL)
        os.remove(path)
        self.folder = os.path.join(common.RUN, name)
        os.makedirs(self.folder, exist_ok=True)
        os.replace(os.path.join(common.CIRCUITS, name, "circuit.net"),
                   os.path.join(self.folder, "circuit.net"))
        import shutil
        shutil.rmtree(os.path.join(common.CIRCUITS, name), ignore_errors=True)
        for file_name, text in (("run.txt", "1 1 0 0.0001 0.000001 1e-12 100000 0.0 0.0 0\n"),
                                ("host.txt", f"{self.PERIOD!r} {self.SAMPLE!r}\n")):
            with open(os.path.join(self.folder, file_name), "w") as file:
                file.write(text)
        if program is None:
            _program[0] = _program[0] or common.build()
            program = _program[0]
        self.run = subprocess.Popen(["stdbuf", "-oL", program], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, text=True, cwd=self.folder)
        self.high = {}
        self.z = [[0.0, 0.0] for _ in range(8 * pairs)]
        self.last = None
        self.judged = self.towards = self.pulses = self.periods = self.turned_round = 0
        self.log = []

    def period(self, volts):
        """One period with these millivolts on these cells (the others
        none): each cell's current, A, and state."""
        lines = [f"v {2 * k} 5000" for k in self.high if k not in volts]
        lines += [f"v {2 * k} {5000 + v}" for k, v in volts.items()]
        self.high = dict(volts)
        self.run.stdin.write("\n".join(lines + ["go"]) + "\n")
        self.run.stdin.flush()
        currents = {}
        while True:
            word = self.run.stdout.readline().split()
            if not word:
                raise RuntimeError("the steering circuit ended")
            if word[0] == "i":
                k = (int(word[1]) - 1) // 2
                currents[k] = int(word[2]) * 1e-12
                self.z[k // 2][k % 2] = int(word[3]) * 1e-6
            if word[0] == "period":
                self.periods += 1
                return currents

    def learn(self, on):
        self.gain = 1.0 if on else 0.0

    def freeze(self):
        pass

    def tic(self, off):
        if self.last is not None:
            row, side, was = self.last
            # (Across his heading: he overshot, which tells nothing.)
            if (off > 0) == (was > 0) and abs(abs(off) - abs(was)) > 1e-9:
                good = abs(off) < abs(was)
                self.judged += 1
                self.towards += good
                # One of the row's pairs that say the other side than was
                # right is turned round: that side's cell set, the other reset.
                right_side = side if good else 1 - side
                against = [j for j in range(self.n)
                           if (self.z[row * self.n + j][right_side] > self.z[row * self.n + j][1 - right_side])]
                if self.gain and against:
                    j = self.rng.choice(against)
                    base = 2 * (row * self.n + j)
                    self.period({base + right_side: self.SET, base + 1 - right_side: self.RESET})
                    self.pulses += 2
                    self.turned_round += 1
        row = max(0, min(7, int((-off / SPAN + 1) * 4)))
        # The row's cells read at once: a side's currents add up.
        base = 2 * row * self.n
        currents = self.period({base + k: self.READ for k in range(2 * self.n)})
        left = sum(abs(currents[base + 2 * j]) for j in range(self.n))
        right = sum(abs(currents[base + 2 * j + 1]) for j in range(self.n))
        side = 0 if left > right else 1
        self.last = (row, side, off)
        self.log.append((row, left, right))
        return self.turn if side == 0 else -self.turn

    def close(self):
        try:
            self.run.stdin.write("end\n")
            self.run.stdin.close()
        except (BrokenPipeError, ValueError):
            pass
        said = self.run.stdout.read().strip().splitlines()
        self.run.wait()
        import shutil
        shutil.rmtree(self.folder, ignore_errors=True)
        return said[-1] if said else ""

    train = Steer.train


def main():
    settings = dict(a.split("=", 1) for a in sys.argv[1:])
    if settings.get("cells", "0") == "2":
        import time
        for seed in [int(s) for s in settings.get("seed", "1").split(",")]:
            began = time.time()
            cells = Wired(seed, float(settings.get("gain", 1)), int(settings.get("turn", 5)),
                          float(settings.get("sigma", 0.05)), pairs=int(settings.get("pairs", 8)))
            rows = cells.train(float(settings.get("minutes", 1)), seed, float(settings.get("span", 180)),
                               tuple(int(v) for v in settings.get("hold", "70,175").split(",")),
                               float(settings.get("window", 5)))
            ratios = [max(a, b) / max(min(a, b), 1e-15) for _, a, b in cells.log[-200:]]
            said = cells.close()
            print(f"seed {seed}, cells in the circuit, gain {cells.gain:g}: within 15 degrees "
                  + " ".join(f"{a:.2f}" for a, _ in rows) + f"; {cells.turned_round} pairs turned round, "
                  f"{cells.periods} periods, the read currents' ratio {min(ratios):.1f} to {max(ratios):.1f}; by row "
                  + " ".join(str(sum(a < b for a, b in cells.z[r * cells.n:(r + 1) * cells.n])) for r in range(8))
                  + f" of {cells.n} pairs say left"
                  + f"; {time.time() - began:.0f} s; {said}", flush=True)
        return
    if settings.get("cells", "0") == "1":
        for seed in [int(s) for s in settings.get("seed", "1").split(",")]:
            cells = Cells(seed, float(settings.get("gain", 1)), int(settings.get("turn", 5)),
                          float(settings.get("sigma", 0.05)), float(settings.get("step", 0.02)),
                          float(settings.get("scatter", 0.3)), float(settings.get("read", 0.05)),
                          stuck=int(settings.get("stuck", 0)))
            rows = cells.train(float(settings.get("minutes", 1)), seed, float(settings.get("span", 180)),
                               tuple(int(v) for v in settings.get("hold", "70,175").split(",")),
                               float(settings.get("window", 5)))
            print(f"seed {seed}, cells, gain {cells.gain:g}: within 15 degrees "
                  + " ".join(f"{a:.2f}" for a, _ in rows) + f"; {cells.pulses} pulses; pairs "
                  + " ".join("L" if a < b else "R" for a, b in cells.z), flush=True)
        return
    minutes = float(settings.get("minutes", 10))
    seeds = [int(s) for s in settings.get("seed", "1").split(",")]
    gain = float(settings.get("gain", 1))
    flip = settings.get("flip", "0") == "1"
    for seed in seeds:
        rows = Steer(seed, gain, flip, settings.get("graded", "0") == "1",
                     int(settings.get("turn", TURN)), float(settings.get("rate", RATE)),
                     float(settings.get("tau", MOTOR_TAU)),
                     float(settings.get("base", BASE_TAU))).train(
                         minutes, seed, float(settings.get("span", SPAN)),
                         tuple(int(v) for v in settings.get("hold", "70,175").split(",")))
        print(f"seed {seed}, gain {gain:g}{', flipped' if flip else ''}: within 15 degrees "
              + " ".join(f"{a:.2f}" for a, _ in rows) + "; moves towards "
              + " ".join(f"{b:.2f}" for _, b in rows), flush=True)


if __name__ == "__main__":
    main()
