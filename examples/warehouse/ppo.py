#!/usr/bin/env python3
"""A station policy that is a small network, trained by PPO (proximal
policy optimization) on halls stepped side by side (hall_env.py).

  ppo.py train [name=number ...] [model=file]
  ppo.py compare [name=number ...] [model=file]

The decision is a robot's alone and comes when it has its load: which
of the four stations near its shelf (hall.ent's `choice`). What the
network is given for it (`look`): for each of the four, how far and to
which side, how many robots are on their way there and how many of them
wait, how many stand in the station's aisle and in the lanes on the way;
and of the robot, how deep in its aisle it is and its battery. What it
is paid: the frames until a robot's next decision, negative (a round
of bringing, perhaps charging, and fetching again); a robot whose round
is not over after `late` frames is paid as if it never ended. Not its
own round's frames, though, but the mean of those who chose near it,
within `near` aisles and `while` frames (`team`: how much of the pay is
that mean): paid for its own round alone a robot goes to the nearest
station at the others' cost, and the hall brings less than with the
least loaded one. Every robot plays the same network. In training a
robot draws its station by how likely the network holds each; played
(`Net`) it takes the likeliest, or draws too (`drawn`: by the hall's
seed and frame, so a game is still its seed). A network trained for a
third as long played better drawn, those who choose in the same frames
all going the same way otherwise; the one here does not.

`train` needs PyTorch; the network it writes (model=, ppo.npz here) is
plain arrays, and playing it (`Net`) needs numpy alone, so `policy.py
compare` plays it too where the file is.

  robots=1000  halls=64  seed=1001   the halls a round of training plays
  frames=2000  a round's frames in each     every=8  frames between orders
  rounds=180   game=20000  a hall starts anew, with a new seed, at this frame
  team=1.0  near=8  while=64   see above
  late=1500    rate=0.0003  passes=4  batch=8192  far=0.9 (a later round's
               part in what a choice is worth)  wide=128 (the layers)

It all runs on the processor: the halls are its threads' anyway, and
the network is small (52 numbers in, two layers of 128).
"""
import os
import sys
import time

import numpy as np

import hall_env

HERE = os.path.dirname(os.path.abspath(__file__))
PER = 12     # numbers a station
OWN = 4      # and of the robot
SIZE = 4 * PER + OWN


def near(hall, every):
    """The robots that may have their load within `every` frames:
    fetching, and that near their shelf."""
    away = np.abs(hall.x - hall.tx) + np.abs(hall.y - hall.ty)
    return np.flatnonzero((hall.task == hall_env.FETCH) & (away <= every))


def look(hall, who):
    """What the network sees for the robots `who`: (len(who), SIZE), and
    which of the four stations are a choice of their own (one that is an
    earlier one again is not)."""
    aisles, rows = hall.aisles, hall.rows
    at = hall.x // 3
    bring = hall.task == hall_env.BRING
    idle = hall.idle > 0
    count = lambda mask, where=None: np.bincount(
        (hall.tx // 3 if where is None else where)[mask], minlength=aisles + 1)
    load = count(bring)
    wait = count(bring & idle)
    column = (hall.x % 3 == 0) & (hall.y >= 2) & (hall.y <= rows - 3)
    inside = count(column, at)
    stood = count(column & idle, at)
    north = count(hall.y < 2, at)
    north_idle = count((hall.y < 2) & idle, at)
    south = count(hall.y > rows - 3, at)
    # (Sums over a stretch of aisles by running sums.)
    run_north = np.concatenate(([0], np.cumsum(north)))
    run_idle = np.concatenate(([0], np.cumsum(north_idle)))
    run_south = np.concatenate(([0], np.cumsum(south)))

    aisle = (hall.tx[who] // 3)[:, None]
    which = np.arange(4)[None, :]
    to = np.where(aisle % 2 == 0, aisle - 3 + 2 * which,
                  aisle - 2 + 2 * (which % 3))
    to = np.clip(to, 1, aisles - 2)
    own = np.ones(to.shape, dtype=bool)
    for k in range(1, 4):
        own[:, k] = (to[:, k:k + 1] != to[:, :k]).all(axis=1)
    low, high = np.minimum(aisle, to), np.maximum(aisle, to) + 1
    span = (high - low).astype(np.float32)
    side = lambda a, d: np.clip(a + d, 0, aisles)
    each = np.stack([
        (to - aisle) / 3.0,
        np.abs(to - aisle) / 3.0,
        load[to] / 8.0,
        wait[to] / 8.0,
        inside[to] / 8.0,
        stood[to] / 8.0,
        (run_north[high] - run_north[low]) / span / 4.0,
        (run_idle[high] - run_idle[low]) / span / 4.0,
        (run_south[high] - run_south[low]) / span / 4.0,
        load[side(to, -2)] / 8.0,
        load[side(to, 2)] / 8.0,
        own.astype(np.float32),
    ], axis=2).astype(np.float32)
    mine = np.stack([
        hall.ty[who] / rows,
        hall.battery[who] / 4000.0,
        (aisle[:, 0] % 2).astype(np.float32),
        inside[aisle[:, 0]] / 8.0,
    ], axis=1).astype(np.float32)
    return np.concatenate([each.reshape(len(who), -1), mine], axis=1), own


class Net:
    """The network played with numpy: a policy for `policy.py` and
    `hall_env.run` (the station it holds likeliest)."""

    def __init__(self, path, every=8, drawn=False):
        with np.load(path) as file:
            self.layers = [(file[f"w{i}"], file[f"b{i}"]) for i in range(3)]
        self.every, self.drawn = every, drawn

    def scores(self, seen):
        h = seen
        for i, (w, b) in enumerate(self.layers):
            h = h @ w.T + b
            if i < 2:
                h = np.tanh(h)
        return h

    def __call__(self, hall):
        order = np.full(len(hall.order), -1, dtype=np.int32)
        who = near(hall, self.every)
        if len(who):
            seen, own = look(hall, who)
            scores = np.where(own, self.scores(seen), -np.inf)
            if self.drawn:
                # (By how likely it holds each, as in training; the draws
                # are the hall's seed's and frame's.)
                scores = scores + np.random.default_rng(
                    [hall.seed, hall.tick]).gumbel(size=scores.shape)
            order[who] = scores.argmax(axis=1)
        return order


def train(given, path):
    import torch
    from torch import nn

    torch.manual_seed(given["seed"])
    rng = np.random.default_rng(given["seed"])
    wide = given["wide"]
    body = lambda out: nn.Sequential(
        nn.Linear(SIZE, wide), nn.Tanh(), nn.Linear(wide, wide), nn.Tanh(),
        nn.Linear(wide, out))
    actor, critic = body(4), body(1)
    with torch.no_grad():
        actor[-1].weight.mul_(0.01)
    optimizer = torch.optim.Adam(
        list(actor.parameters()) + list(critic.parameters()), lr=given["rate"])

    def save():
        arrays = {}
        for i, layer in enumerate(actor[::2]):
            arrays[f"w{i}"] = layer.weight.detach().numpy()
            arrays[f"b{i}"] = layer.bias.detach().numpy()
        np.savez(path, **arrays)

    count, robots, every = given["halls"], given["robots"], given["every"]
    next_seed = given["seed"]

    def fresh():
        nonlocal next_seed
        next_seed += 1
        return hall_env.Hall(robots=robots, seed=next_seed - 1,
                             ring=given["ring"])

    # (The halls start at different frames of a game, so a round has all
    # of a game's stretches in it: the first frames by the seed's choice.)
    halls = [fresh() for _ in range(count)]
    lib = halls[0]._lib
    import ctypes
    worlds = (ctypes.c_void_p * count)(*[h._world for h in halls])
    threads = max((os.cpu_count() or 2) - 1, 1)
    spread = max(given["game"] // given["frames"], 1)
    for i, hall in enumerate(halls):
        hall.step((i % spread) * given["frames"])
    n = len(halls[0].order)
    # Of every robot of every hall, the choice it was last given and has
    # not taken yet (seen, which, how likely, what it was held worth).
    seen = np.zeros((count, n, SIZE), dtype=np.float32)
    owns = np.ones((count, n, 4), dtype=bool)
    which = np.full((count, n), -1, dtype=np.int64)
    chance = np.zeros((count, n), dtype=np.float32)
    worth = np.zeros((count, n), dtype=np.float32)
    scale = 300.0
    began = time.time()

    for round_ in range(given["rounds"]):
        taken = []    # (hall, robot, frame, aisle, seen, own, which, chance, worth)
        brought = 0
        for _ in range(0, given["frames"], every):
            asked = [(i, near(hall, every)) for i, hall in enumerate(halls)]
            looks = [look(halls[i], who) for i, who in asked]
            batch = torch.from_numpy(np.concatenate([s for s, _ in looks]))
            own = torch.from_numpy(np.concatenate([o for _, o in looks]))
            with torch.no_grad():
                scores = actor(batch).masked_fill(~own, -1e9)
                held = critic(batch)[:, 0].numpy()
                choice = torch.distributions.Categorical(logits=scores)
                drawn = choice.sample()
                likely = choice.log_prob(drawn).numpy()
            drawn = drawn.numpy()
            at = 0
            for (i, who), (s, o) in zip(asked, looks):
                to = slice(at, at + len(who))
                at += len(who)
                seen[i, who], owns[i, who] = s, o
                which[i, who], chance[i, who] = drawn[to], likely[to]
                worth[i, who] = held[to]
                halls[i].order[who] = drawn[to]
            before = [hall.task.copy() for hall in halls]
            was = sum(hall.brought for hall in halls)
            lib.hall_step_many(worlds, count, every, threads)
            brought += sum(hall.brought for hall in halls) - was
            for i, hall in enumerate(halls):
                went = np.flatnonzero((before[i] == hall_env.FETCH)
                                      & (hall.task == hall_env.BRING)
                                      & (which[i] >= 0))
                if len(went):
                    taken.append((np.full(len(went), i), went,
                                  np.full(len(went), hall.tick),
                                  hall.x[went] // 3,
                                  seen[i, went], owns[i, went], which[i, went],
                                  chance[i, went], worth[i, went]))
                    which[i, went] = -1

        hall_of, robot, frame, aisle, saw, own, did, logp, value = [
            np.concatenate(part) for part in zip(*taken)]
        # A robot's choices in a row: each is paid the frames to the next
        # one; the last of the round is only what the one before leads to,
        # unless it is `late` already.
        order = np.lexsort((frame, robot, hall_of))
        hall_of, robot, frame, aisle, saw, own, did, logp, value = [
            a[order] for a in (hall_of, robot, frame, aisle, saw, own, did,
                               logp, value)]
        same = (hall_of[1:] == hall_of[:-1]) & (robot[1:] == robot[:-1])
        last = np.append(~same, True)
        now = np.array([halls[i].tick for i in hall_of])
        pay = np.zeros(len(frame), dtype=np.float32)
        pay[:-1][same] = -(frame[1:] - frame[:-1])[same] / scale
        over = last & (now - frame >= given["late"])
        pay[over] = -given["late"] / scale / (1 - given["far"])
        keep = ~last | over
        if given["team"] > 0:
            # Part of a choice's pay is what those who chose near it got,
            # in place and in time: a robot is paid for its neighbours'
            # short rounds too, not for its own at their cost.
            group = ((hall_of * 4096 + aisle // given["near"]) * 4096
                     + frame // given["while"])
            _, index = np.unique(group[keep], return_inverse=True)
            mean = (np.bincount(index, weights=pay[keep])
                    / np.bincount(index))[index]
            pay[keep] = (1 - given["team"]) * pay[keep] + given["team"] * mean
        gain = np.zeros(len(frame), dtype=np.float32)
        ahead, far, trace = 0.0, given["far"], 0.95
        for k in range(len(frame) - 1, -1, -1):
            if last[k]:
                # (The last: what it was held worth stands for the rest.)
                ahead = 0.0
                if over[k]:
                    ahead = pay[k] - value[k]
                gain[k] = ahead
                continue
            ahead = pay[k] + far * value[k + 1] - value[k] + far * trace * ahead
            gain[k] = ahead
        target = (gain + value)[keep]
        gain = gain[keep]
        saw, own, did, logp = saw[keep], own[keep], did[keep], logp[keep]
        gain = (gain - gain.mean()) / (gain.std() + 1e-8)

        saw_t, own_t = torch.from_numpy(saw), torch.from_numpy(own)
        did_t, logp_t = torch.from_numpy(did), torch.from_numpy(logp)
        gain_t, target_t = torch.from_numpy(gain), torch.from_numpy(target)
        for _ in range(given["passes"]):
            mixed = torch.randperm(len(saw))
            for start in range(0, len(saw), given["batch"]):
                b = mixed[start:start + given["batch"]]
                choice = torch.distributions.Categorical(
                    logits=actor(saw_t[b]).masked_fill(~own_t[b], -1e9))
                ratio = torch.exp(choice.log_prob(did_t[b]) - logp_t[b])
                clipped = torch.clamp(ratio, 0.8, 1.2)
                loss = (-torch.min(ratio * gain_t[b], clipped * gain_t[b]).mean()
                        + 0.5 * (critic(saw_t[b])[:, 0] - target_t[b]).pow(2).mean()
                        - 0.01 * choice.entropy().mean())
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(actor.parameters()) + list(critic.parameters()), 0.5)
                optimizer.step()

        stuck = sum(hall.since >= 0 for hall in halls)
        rounds_of = -pay[~last] * scale
        print(f"round {round_ + 1}: {brought / count / given['frames'] * 1000:.1f} "
              f"brought a hall in 1,000 frames, a robot's round "
              f"{rounds_of.mean():.0f} frames, {len(saw)} choices, "
              f"{int(over.sum())} late, {stuck} halls with a robot stuck, "
              f"{time.time() - began:.0f} s", flush=True)
        save()
        # A hall whose game is over, or that stands, starts anew.
        for i, hall in enumerate(halls):
            if hall.tick >= given["game"] or hall.since >= 0:
                hall.close()
                halls[i] = fresh()
                worlds[i] = halls[i]._world
                which[i] = -1
    for hall in halls:
        hall.close()
    print(f"written to {path}")


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    given = {"robots": 1000, "halls": 64, "seed": 1001, "frames": 2000,
             "every": 8, "rounds": 180, "game": 20000, "late": 1500,
             "passes": 4, "batch": 8192, "wide": 128, "ring": 0, "seeds": 8,
             "near": 8, "while": 64}
    real = {"rate": 0.0003, "far": 0.9, "team": 1.0}
    path = os.path.join(HERE, "ppo.npz")
    for setting in sys.argv[2:]:
        name, _, value = setting.partition("=")
        if name == "model":
            path = value
        elif name in given:
            given[name] = int(value)
        elif name in real:
            real[name] = float(value)
        else:
            raise SystemExit(f"{name}: not something to give (see the top "
                             f"of ppo.py)")
    given.update(real)
    if what == "train":
        train(given, path)
    elif what == "compare":
        import policy
        seeds = list(range(given["seed"], given["seed"] + given["seeds"]))
        named = [("the seed's", hall_env.seeded),
                 ("least loaded", hall_env.least_loaded)]
        weights = os.path.join(HERE, "weights.txt")
        if os.path.exists(weights):
            named.append(("four weights",
                          hall_env.Scored(policy.read_weights(weights))))
        named.append(("ppo", Net(path, given["every"])))
        named.append(("ppo drawn", Net(path, given["every"], True)))
        policy.compare(named, seeds, given)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
