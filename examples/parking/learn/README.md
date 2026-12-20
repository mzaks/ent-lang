# A learned belief for the parker

The parker (`../parker.ent`) drives by what the vehicle believes: a pose
reckoned from the wheels, and a grid of what the sensors have reported
(`../believe.ent`). The search and the vehicle's kinematics are exact and
stay as they are. What is learned here is the part that is not known:
what is round the vehicle where the grid is wrong (a plain face the
cameras do not hold, what the body hides, what moves), and where things
that move will be a second or two on, which a grid cannot say.

The shape is a JEPA's, as `examples/jepa` has it for Pac-Man: an encoder
of what is sensed, a carried state, a predictor that guesses the state
some steps on from how the vehicle will have moved, its target the state
the network itself has then, held still. Heads read from the state what
the parker needs. Other than in Pac-Man the heads' output is a change to
what the grid says: a network that has learned nothing is the grid.

## What is here

- `yards.ent`: places made at random, one for every vehicle (bays or a
  gap at the kerb, turned by any angle), with someone walking, a trolley,
  a passing car.
- `record.ent`: vehicles parked in them by the parker, on all cores; five
  times a second what the sensors reported, how the vehicle believes it
  moved, the truth along 360 rays from the body's middle, and what the
  grid holds along the same rays. The file's layout is at its top.
- `check/data.py`: `parking.bin` as numpy arrays.
- `check/look.py`: a picture of some records (numpy alone).
- `check/bar.py`: what the grid knows against the truth: the bar.
- `check/seen.py`: how much of what the grid lacks the cameras have in
  sight now.
- `belief.ent`, `belief.mojo`, `belief.build`: the network on the GPU, a
  Mojo device as `examples/jepa`'s: its layers products of matrices
  (cuBLAS), the rest kernels, gradients by hand.
- `learn.ent`: reads a recording to learn from and one to be held
  against, trains, writes `belief.bin`.
- `check/belief.py`: the same network in numpy, slow: the reference (its
  loss of a batch is the GPU's to six places) and the judge of a
  `belief.bin` against the grid.

```
ENT_PARALLEL_MIN=1 tools/ent build --parallel -I examples/parking \
  examples/parking/learn/record.ent -o record
OMP_NUM_THREADS=10 ./record 32 18 1 100     # 32 vehicles (4 GB), 18 rounds, seed 1
python3 examples/parking/learn/check/bar.py parking.bin
tools/ent run -I examples/parking examples/parking/learn/learn.ent -- \
  train/parking.bin test/parking.bin 200 384 1 128   # epochs, hidden, seed, batch
python3 examples/parking/learn/check/belief.py judge test/parking.bin belief.bin 128
```

## Stages

1. The recorder, and the bar (done).
2. A network that says what is round the vehicle now and ahead, held
   against the grid on records it has not seen (does not clear the bar
   yet: below).
3. The same in ent with the training on the GPU, as `examples/jepa`
   (done: `learn.ent`).
4. The parker on it: the field it searches made of the network's rays
   where they differ from the grid, and `watch` asking where what moves
   will be instead of standing until it has passed.
5. The places that fool the sensors (`../scenes.ent` 5 to 8), and the
   dark.

## First numbers (2026-12-20)

576 episodes to learn from (seed 1, 143,133 records), 160 held out
(seed 2, 40,855 records); the parker on the grid parked in 82% of the
held-out episodes and touched something in 20%.

The grid, on the held-out records: where the truth has something within
15 m it has nothing on 12% of the rays (4% within 2 m of the body, 9%
within half a metre); where it has something it is off by 2 cm (median),
7.5 cm at nine in ten. Where something that moves is nearest, a second
on, the grid of now has nothing there on 24% of the rays, and 28% two
seconds on.

`check/belief.py`, 384 hidden units, 12 times through (6 minutes on the
processor), one seed: it has nothing on 5% of the rays (2% within half a
metre), but where the grid had nothing its range is off by metres, it
makes the grid's good ranges a little worse (3.2 cm), says 10 cm or more
too little room round the body in 16% of the near records (the grid 1%),
and is no better than a still world on what moves, now or ahead. So far
it has learned that something is there, not where. Not a result yet: one
short run of a small network, its loss still falling.

## On the GPU (2026-12-20)

`learn.ent` on the RTX 4050: 200 epochs (11,000 batches of 128 windows of
50 records, 384 hidden) in 12.5 minutes, where numpy took 6 minutes for
12 epochs of batches of 48. The loss of a held-out batch from the
written weights is the same in numpy (0.489774), and the gradients agree
with differences of the loss to half a percent
(`test/Integration/parking_belief_gpu.test`).

Two things were changed after the first long run. The loss of a range was
in metres, so the rays of which the grid knows nothing (metres off)
outweighed all else and the grid's good ranges were given up for them:
it is now over half a metre and the truth's range, with its bend at
1 cm. And the network had the cameras' rays only as they come, each from
its camera: it now has their points of now along the 360 rays as well,
and its word is a change to "what is known", the nearer of the grid and
those points.

One seed, held-out records, now:

| | the grid | what is known | the network |
|---|---|---|---|
| rays with nothing where there is something | 12.1% | 8.4% | 2.5% |
| the same within 0.5 m of the body | 8.8% | 8.0% | 2.4% |
| range off, median / nine in ten | 2.0 / 7.5 cm | 2.9 / 11.9 cm | 3.6 / 31.9 cm |
| what moves: nothing / more than 25 cm off | 15.0% / 16.9% | 6.1% / 10.0% | 16.0% / 15.5% |
| something where there is nothing | 0.7% | 7.8% | 7.5% |
| 10 cm or more too little room (near records) | 1.1% | 1.2% | 19.3% |

It does not clear the bar. What it has learned is still that something
is there (where nothing is known it finds 85% of the rays, 3 m off at the
median); it loses what the cameras' points gave on what moves, and ahead
it is worse than a still world (what moves, 1 s on, more than 25 cm off:
42% against 34%). What the numbers say of why:

- It has learned the records by heart: the loss on what it learns from
  falls to 0.40 while the held-out one stays at 0.49 from epoch 40 on.
  576 episodes are too few for 5 million weights; the recorder makes more
  for the asking.
- One layer from 384 units to 360 ranges cannot leave a good range alone
  and move its neighbour. A head that works a ray at a time, on that ray's
  and its neighbours' numbers and the state, is the next thing to build.
- "What is known" itself says something on 7.8% of the rays where the
  truth has nothing (the grid 0.7%): the cameras' points include what the
  truth along the rays does not count (to be looked into: kerbs, most
  likely), and the network inherits it.
