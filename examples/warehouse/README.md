# A warehouse of robots: the same hash on one thread, on all and on a GPU

`warehouse.ent` is a fleet of robots on the floor of a warehouse: 10,000
of them where nothing else is said, up to 131,072. Each fetches from a
shelf, brings what it fetched to a station and goes to charge when its
battery is low; now and then one breaks down and stands for 64 frames. A
tile holds one robot, so they wait for one another and queue. Seeded
noise decides the errands and the breakdowns.

Every frame gives a hash of all the robots (where each is, what it is
doing, its battery, its errand), and the program says it with the digest
of all the frames' hashes so far. The numbers are the same however the
program is built:

```
tools/ent build examples/warehouse/warehouse.ent -o warehouse
tools/ent build --parallel examples/warehouse/warehouse.ent -o warehouse-all
tools/ent build --gpu examples/warehouse/warehouse.ent -o warehouse-gpu
./warehouse robots=100000 frames=1000 seed=1 say=500
./warehouse-all robots=100000 frames=1000 seed=1 say=500
./warehouse-gpu robots=100000 frames=1000 seed=1 say=500
```

```
frame 500: hash 8102751278351237277 digest 5129088510886326127, 124979 brought, 43593458 moves
frame 1000: hash 11740656992249906823 digest 7852331915912355428, 290948 brought, 82835162 moves
100000 robots, 10001 aisles of 100, seed 1, rings of 64: 1000 frames
335982 fetched, 290948 brought, 21770 charged, 11613 broke down, 82835162 moves
digest 7852331915912355428
stuck: none
```

On a Ryzen AI 9 HX 370 with an RTX 4050, on mains, one run each
(2026-12-15), those 1,000 frames of 100,000 robots took 20.5 s on one
thread, 7.8 s on all (built with `ENT_CFLAGS=-march=native`) and 0.71 s
on the GPU.

`hall.ent` is the warehouse, a module; `warehouse.ent` runs it, and its
first lines say what it may be given (`name=number`, in any order;
`given.ent` reads them). `show.ent` is the same hall in a window,
`env.ent` with `env.c` the library that `hall_env.py` gives to Python,
`policy.py` what compares and learns policies on it, `ppo.py` a network
trained by PPO. `contracts.ent` has what must hold of the hall after every
frame, and `checked.ent` runs the hall with that looked at.

## A run that got stuck, found and gone back in

Since a run is its seed and nothing else, a failure that one seed in
thousands has can be searched for, and when found it is there again
every time, to be gone back in. The failure here is one of the
warehouse's own: robots that wait for one another in a ring all go at
once, if the ring is no longer than `ring=` says (64 where nothing is
said); a longer ring stands for good, and the hall fills up behind it.
A robot that has wanted a tile for 1,000 frames (`patience=`) counts as
stuck, and a run says at its end how many are and since which frame.

`check/sweep.py` runs many seeds side by side. 1,000 robots for 20,000
frames, with rings of up to 44 going round, seeds 1 to 3,000 (about four
minutes on the HX 370's threads, each run on one):

```
$ examples/warehouse/check/sweep.py ./warehouse 1 3000 robots=1000 frames=20000 ring=44
seed 1287: 877 robots stuck, the first at frame 12551 (digest 12549271223777861788)
1 of 3000 seeds stuck (robots=1000 frames=20000 ring=44)
```

With rings of up to 64 none of the first 96 seeds got stuck, with rings
of up to 32 two of 192, with 26 and with 20 sixty-eight of 192, with 16
all of 96.

`check/when.py` goes back in that run to where it began. The run is done
once more, saving its world every 1,000 frames (`keep=1000`); any frame
is then the nearest world saved before it (`from=`) and the frames from
there, which are the run's own. It finds the ring that stands at the
end, then by halving the first frame at which all its robots stood where
they stand in it (14 frames looked at, 3 s in all), and shows the floor
the frame before and at that frame, each robot of the ring an arrow to
the tile it is headed for:

```
$ examples/warehouse/check/when.py ./warehouse kept seed=1287 robots=1000 frames=20000 ring=44
1000 robots, seed 1287, rings of up to 44, 20000 frames: digest 12549271223777861788
877 robots stuck at the end, the first at frame 12551

a ring of 56 robots, closed at frame 11768 by robot 443 (rings of up to 44 go round; this one stands)
frame 11767:
  x=134..163
  y=0    o>>>>>>*>>>>>>>>>>>>>>>>>>>>v.
  y=1    o^<<<<*.<<<<<<<<<<<<<<<<<<<<<o
  y=2    #o##.##^##.##o##.##o##.##o##.#
  y=3    #o##.##o##.##o##.##o##.##o##.#
frame 11768:
  x=134..163
  y=0    o>>>>>>>>>>>>>>>>>>>>>>>>>>>v.
  y=1    o^<<<<<*<<<<<<<<<<<<<<<<<<<<<o
  y=2    #o##.##.##.##o##.##o##.##o##.#
```

Robot 443 comes up the aisle at x=141 into the one free tile of the
inner lane, and the two lanes between the aisles at x=135 and x=162
are a ring of 56: nobody in it has a free tile ahead. That is 783 frames
before the first robot had waited long enough to count as stuck.

`check/diff.py` runs the seed twice, with one thing changed, and says
where the two runs part:

```
$ examples/warehouse/check/diff.py ./warehouse seed=1287 robots=1000 frames=20000 ring=44 -- ring=64
one:   seed=1287 robots=1000 frames=20000 ring=44: digest 12549271223777861788
other: ring=64: digest 2121575911780561808
the same for 11771 frames; they differ from frame 11772
56 robots differ at frame 11772:
  robot 4: x 149 | 150, battery 1874 | 1873, idle 61 | 0
  ...
```

The same for 11,771 frames, and at the next the 56 robots of the ring
have gone a tile on in the one and not in the other (three frames after
the ring closed: robot 37 was handing over at its station till then). With rings of up to 64
the seed runs its 20,000 frames with nobody stuck.

What this is and is not:

- Going back is going forward again from a saved world: the frames are
  the same ones because a run is the same every time, not because
  anything is undone. A world of 1,000 robots is a file of 0.45 MB,
  nothing packed: 20 such files for this run. (It was 14.6 MB while the
  room the loops have for what their robots send was written with it;
  that room is no part of a saved world now, `docs/syntax.md`.)
- A world saved by one build is read by another: saved on the GPU, gone
  on from on one thread, and the other way, to the same digest
  (`test/Integration/warehouse_gpu.test`).
- The ring limit is an argument so that there is something to find: the
  failure is real (a longer ring does stand) but the rate of it was
  chosen, by the limit of 44. With the limit of 64 no stuck run has been
  found, in 96 seeds of 1,000 robots.
- `when.py` knows what it is looking for (a ring); `diff.py` compares the
  robots alone, not the tiles or the tallies.

## A run that is looked over

```
tools/ent run examples/warehouse/checked.ent -- robots=2000 frames=300
```

A contract is a system that looks and changes nothing: `one_to_a_tile`
(`contracts.ent`) asks after every frame, of each robot that went, that
the tile it is on holds it and nobody else, with an `assert`. Where one
does not hold the program stops in that frame, says which `assert` it was
and exits with 3. `checked.ent` is `warehouse.ent`'s run with that system
after `frame()`, for when the hall is worked on; the other programs do
without, and the digest is the same
(`test/Integration/warehouse_checked.test`, which also puts two robots on
a tile, to see it caught).

## In a window

```
tools/ent build examples/warehouse/show.ent -o show
./show robots=1000 seed=1287 ring=44 to=11800
```

![The hall of seed 1287 at frame 11800: the ring in the north lanes, and the aisles filling behind it](ring.png)

The floor from above, every robot a dot: blue on its way to a shelf,
orange loaded, green to a charger, paler while it stands to load, hand
over, charge or mend, and the redder the longer it has wanted a tile and
not gone. Above is the stuck run of the last section at frame 11,800,
32 frames after its ring closed: the ring in the two north lanes, and
the aisles under it filling with loaded robots that cannot get out.

Space holds the robots; the arrows right and left go a frame on and a
frame back, Page Down and Page Up a hundred; up and down change how many
frames of theirs go to one of the window's; J goes to the robot that has
waited longest, F shows all of the floor, P writes the window's picture;
the wheel and the mouse held down move the floor. Going back is what
`check/when.py` does: the program saves its world every 1,000 frames,
and a frame before this one is the nearest world saved before it and the
frames from there. `to=N` goes to a frame at once and holds there;
`picture=file` with it writes the picture and ends (how the one above
was made).

Tried on this machine's desktop (Hyprland), by keys sent to the window:
from frame 13,000 back to 11,798 over two saved worlds, on a frame, the
jump, and the pictures. The mouse was not tried, nor a hall of more than
1,000 robots, nor the GPU's build.

## From Python

```
python3 examples/warehouse/hall_env.py        # builds build/warehouse/libhall.so
```

```python
import hall_env

hall = hall_env.Hall(robots=1000, seed=1)
for _ in range(500):
    hall.order[:] = hall_env.least_loaded(hall)   # a policy
    hall.step(8)
print(hall.brought, hall.digest)
```

A `Hall` is a world of the library. Its robots' fields are numpy arrays
that are the world's own memory, nothing copied: `x`, `y`, `tx`, `ty`,
`task`, `wait`, `battery`, `jobs`, `idle`, `heading` to read, and
`order` to write. The order is the one decision the hall leaves open:
which of the four stations near its shelf a robot brings its load to
(0 to 3 from the west; -1, the seed's choice, as with no host). A policy
is a function of a hall that gives every robot's order; `hall_env.py`
has the seed's, the least loaded station, and `Scored`, the station of
the best weighted sum of its distance, the robots on their way to it,
those of them waiting, and its side.

`Halls` is many halls stepped at once on threads of the library's, a
world a thread's: what each says is what it says alone. `policy.py
compare` plays every policy on the same seeds so, and `policy.py learn`
looks for `Scored`'s four weights by the cross-entropy method (16
weightings a round on 8 seeds each: 128 halls at once), then compares on
seeds it has not seen.

What `check/env.py` looks at, on halls of 300 robots
(`test/Integration/warehouse_env.test`):

- With no orders a hall says the digest `warehouse.ent` says.
- A policy says the same digest twice; and its orders, written down and
  given again to a new hall, say it a third time. A game is its seed and
  its orders.
- A world saved on the way and loaded into another hall goes on to the
  same digest, and `warehouse.ent` goes on from that file too (`from=`).
- Eight halls stepped at once on four threads say what each says alone.

What the policies bring, each on the same seeds, orders every 8 frames:
loads brought on average and in the worst seed (HX 370 on mains, the
halls side by side on its threads; a run is the same every time, so
what varies is the seed):

| hall, frames, seeds | the seed's | nearest | least loaded | learned |
|---|---|---|---|---|
| 1,000 robots, 4,000, 201 to 264 | 13,020 (12,561) | 13,009 (12,706) | 13,482 (13,259) | 13,627 (13,385) |
| 1,000 robots, 20,000, 201 to 264 | 66,413 (64,363) | 48,656 (38,710) | 68,774 (68,121) | 69,902 (69,203) |
| 10,000 robots, 20,000, 201 to 216 | 658,792 (653,728) | 649,743 (638,737) | 691,975 (689,962) | 698,344 (696,784) |

- The station with the fewest robots on their way brings 3.5 to 5% more
  than the seed's choice, and its worst seed more than the seed's choice
  on average. Nobody stuck in any of its games or the seed's.
- The nearest station is no better in a short game and stops the hall
  in a long one: a robot stuck in every seed of 20,000 frames.
- How often orders are given: every frame as every 8 (13,513 and 13,458
  on seeds 1 to 64, the seed's 13,023); every 64 frames the gain is gone
  (13,178 where the seed's choice brings 13,133, 4,032 frames).
- The seed that got stuck above (1287, rings of up to 44) does not with
  the least loaded station: 68,815 brought, where the seed's choice
  stops at 41,726. One seed: that this jam is one a policy can stay out
  of, not that it stays out of jams.
- Learned: `weights.txt`, from `policy.py learn frames=20000` (12 rounds
  on seeds 1 to 96, 19 minutes with the compiler being built beside it):
  -1.51 for an aisle of distance, -1.25 for a robot on its way, -0.60
  for one of them waiting, 0.04 for the side. 0.9 to 1.6% more than the
  least loaded station on seeds it has not seen, in a hall ten times the
  size too. Weights learned in games of 4,000 frames (2 minutes) bring
  68,889 in games of 20,000: no more than the least loaded station.

That learning is a search over four numbers, by games played whole: no
network, no reward by the step. The comparison's 192 halls of 1,000
robots for 4,000 frames take 10 s, policies in numpy included: about
77,000 frames of a hall a second.

### A network, by PPO

```
python3 -m venv build/warehouse/venv
build/warehouse/venv/bin/pip install numpy torch
build/warehouse/venv/bin/python examples/warehouse/ppo.py train
python3 examples/warehouse/ppo.py compare seed=201 seeds=64 frames=20000
```

`ppo.py` trains a small network (52 numbers in, two layers of 128, a
score for each of the four stations) by PPO, proximal policy
optimization, the usual way of reinforcement learning. A robot is asked
when it has its load; it sees, for each of its four stations, how far
and to which side, the robots on their way there and those of them
waiting, those standing in the station's aisle and in the lanes on the
way, and of itself how deep in the aisle it is and its battery. Every
robot plays the same network. Training needs PyTorch; the network it
writes, `ppo.npz`, is plain arrays played by numpy alone, and
`policy.py compare` plays it where the file is.

The same seeds as the table above, loads brought on average (worst
seed):

| hall, frames | least loaded | four weights | the network |
|---|---|---|---|
| 1,000 robots, 4,000 | 13,482 (13,259) | 13,627 (13,385) | 13,621 (13,360) |
| 1,000 robots, 20,000 | 68,774 (68,121) | 69,902 (69,203) | 69,879 (69,115) |
| 10,000 robots, 20,000 | 691,975 (689,962) | 698,344 (696,784) | 697,876 (696,812) |

- The network brings what the four weights bring, to a part in a
  thousand, and 0.9 to 1.6% more than the least loaded station; nobody
  stuck, and seed 1287 with rings of up to 44 not either (69,782). It
  was trained on halls of 1,000 robots and plays one of 10,000 as well.
  It does not bring more than four numbers found by search: either what
  it sees more of does not help, or this training does not find it.
- What a robot is paid decides it. Paid the frames of its own round
  (from one load to the next), negative, a robot learns to go to the
  nearest station at the others' cost: 67,429 in games of 20,000, under
  the least loaded station's 68,774. Paid the mean of the rounds of
  those who chose within 8 aisles and 64 frames of it: 69,461 with half
  the pay shared, 69,735 with all of it (60 rounds of training each).
  Within 16 aisles and 128 frames: 68,661.
- Training: 64 halls of 1,000 robots side by side, begun at different
  frames of a game of 20,000, 2,000 frames a round, about 380,000
  choices a round, 180 rounds in 21 minutes, all on the processor (the
  halls are its threads' anyway; a network this small is no work for a
  GPU). What it brought in training stopped rising at about round 80.
  One run of each setting, one seed of the network's own.
- The network's choices drawn by how likely it holds each, as in
  training, bring the same or a little less than its likeliest (13,577,
  69,879, 696,791); of a network trained 60 rounds the drawn brought
  more (69,735 and 69,186).

### What is left to bring

```
python3 examples/warehouse/check/oracle.py seeds=8
```

`check/oracle.py` plays a game by looking ahead in the hall itself:
every 8 frames the world is saved and loaded into 16 other halls, each
given other stations for the robots about to choose (the first the four
weights' own choice, the others that with about a third of them
changed), each played 400 frames on by the four weights, and the game
takes the orders of the one that brought most. Games of 4,000 frames,
1,000 robots, loads brought on average:

| tries, frames ahead | seeds | looking ahead | the four weights alone |
|---|---|---|---|
| 16, 400 | 201 to 208 | 14,043 | 13,660 |
| 16, 1,000 | 201 to 204 | 14,015 | 13,735 |
| 48, 400 | 201 to 204 | 14,132 | 13,735 |

2 to 2.9% more, and more in every one of the 16 games (by 206 to 552
loads): there is more to bring than the four weights and the network
do. More tries bring a little more, looking further ahead does not.
It is the least there is, the tries being changes at random; and it is
a measure, not a policy: a game takes about a minute with 16 tries,
some 200 times a policy's. Not tried: games of 20,000 frames, a hall of
10,000 robots, the network in the four weights' place, and a network
taught what the look-ahead chooses, which is what would come next.

- The library is the processor's: a process has one world on a GPU
  (`docs/syntax.md`, The world), so many halls at once are threads.
- A world saved here is `show.ent`'s and `warehouse.ent`'s too (`from=`
  and `folder=`): a game played from Python is looked at in the window
  from any frame it was saved at, the orders as they stood then, since
  nothing gives new ones there. Tried once: 1,000 robots under the least
  loaded station for 2,000 frames, saved, and 1,000 frames on in the
  window and in Python: the same world, byte for byte.

## On other machines

`aws/` has what runs the hall on rented machines (its README: the
steps, the scripts, what they cost). One hall is far too small to split
over machines, so they are for more halls, each its own seed: the same
seeds must say the same digests whatever the processor, and many seeds
say how often a hall gets stuck. `aws/laptop.txt` is the HX 370's seeds
1 to 3,000 (1,000 robots, 20,000 frames, rings of up to 44), a line a
seed: its digest, how many robots stuck, the first one's frame.

Two servers, the compiler built on each from this repository: AMD
(c7a.16xlarge, EPYC 9R14, 64 cores) and ARM (c8g.16xlarge, Graviton4,
Neoverse V2, 64 cores), another instruction set.

| | AMD | ARM | the HX 370 |
|---|---|---|---|
| seeds 1 to 3,000, a seed's line | all 3,000 the same | all 3,000 the same | |
| 100,000 robots, 1,000 frames, one thread | digest 7852331915912355428, 18.5 s | the same, 21.6 s | the same, 20.5 s |
| the same on all threads (`--parallel`) | the same digest, 6.6 s | the same, 3.8 s | the same, 7.8 s |
| seeds a second, a seed a thread | 53 | 50 | 12 |

And a third, for its GPU (g5.2xlarge: NVIDIA A10G, 8 threads of an EPYC
7R32): the hall of 100,000 robots built `--gpu` says the same digest in
0.75 s (the RTX 4050 here in 0.71 s), on one thread in 28.9 s and on
all 8 in 14.8 s, and its seeds 1 to 3,000 are the same lines. So two
instruction sets, four processors and two GPUs say one thing.

A million seeds (1 to 1,000,000), the first 3,000 and the next 100,000
on both servers and all the same there, the rest on the ARM one (997,000
seeds in 5 hours 27 minutes, 51 a second):

- In 298 a robot was stuck at the end: one in 3,356, and the rate lies
  between one in 2,996 and one in 3,759 nineteen times of twenty. The
  one seed in the first 3,000 had left it between one in 530 and one in
  17,000; the first 103,000, with 22, between one in 3,092 and one in
  7,089.
- In 18 more a robot was stuck for a time (it wanted a tile for 1,000
  frames) and none was at the end: a hall can come free again. What
  happened in those was not looked at.
- The first robot stood at frame 1,430 in the earliest and at 19,944 in
  the latest, in half of them by 12,199: 10 and 13 in the first two
  stretches of 2,000 frames, 24 to 47 in each of the others. A longer
  game would have more.
- Of the 1,000 robots, 42 to 902 stuck at the end; in 240 of the 298
  between 800 and 899, in 61 fewer than 850: mostly the whole hall, at
  times a part of it.
- `aws/stuck.txt` has their lines, the 298 and the 18. Any of them is run
  again here by its seed: `seed=22669` and
  `seed=4974` on the HX 370 say the server's digest, robots and frame.

Under the policies, played from Python on the library, a game a
process (`aws/policies.py`, on the AMD server; 20,000 frames, rings of
up to 44, orders every 8 frames):

| | the seed's choice | least loaded | four weights | the network |
|---|---|---|---|---|
| the 316 seeds of `aws/stuck.txt`: with a robot stuck at the end | 298 | 0 | 0 | 0 |
| loads brought in them, on average | 40,283 | 68,674 | 69,859 | 69,840 |
| seeds 1 to 100,000: with a robot stuck at the end | 21 | 12 | 0 | 1 |
| loads brought in them, on average | | 68,700 | 69,878 | 69,870 |

- No policy gets a hall stuck that the seed's choice does, and the
  seed's own choice from Python says the sweep's digest in all 316.
- The least loaded station gets halls of its own stuck, 12 in 100,000
  (seeds 874, 1301, 16684, 39772, 40946, 54350, 67658, 76985, 77094,
  80856, 83982, 94049), none of them a seed the seed's choice gets
  stuck: one in 8,333, between one in 4,767 and one in 14,567 nineteen
  times of twenty, where the seed's choice has one in 4,762 (3,115 to
  7,280). That a policy keeps the halls going that were known to stand
  says nothing of the others.
- The network has one (seed 45788, 891 robots, the first at frame
  12,889): between one in 17,653 and one in 566,507. The four weights
  have none: fewer than one in 26,032.
- So the four weights bring 5% more than the seed's choice and were
  not seen to stop a hall in 100,000; of a million nothing is known.
  What happened in the 13 halls was not looked at. (A robot stuck for a
  time and free at the end is not counted for the policies: a game
  from Python says only the end.)

More machines at once (`aws/scale.sh`: four c7a.4xlarge of 16 cores,
4,000 seeds a machine, each its own stretch of the million):

| machines | seeds | seconds | seeds a second |
|---|---|---|---|
| 1 | 4,000 | 273 | 14.7 |
| 2 | 8,000 | 272 | 29.4 |
| 4 | 16,000 | 273 | 58.7 |

Twice the machines, twice the halls: a seed is its own and nothing goes
between them. The 28,000 lines are the ARM server's for those seeds.

The limit of the rings that go round, seeds 1 to 100,000 at each (one
limit a machine of those four, 1 h 53 min to 2 h 11 min; 44 from the
sweep above):

| rings of up to | a robot stuck at the end | one in | between |
|---|---|---|---|
| 40 | 1,288 | 78 | 74 and 82 |
| 44 | 21 | 4,762 | 3,115 and 7,280 |
| 48 | 21 | 4,762 | the same seeds |
| 52 | 21 | 4,762 | the same seeds |
| 64 | 1 | 100,000 | 17,653 and 566,507 |

- With 44, 48 and 52 every one of the 100,000 seeds says the same line,
  digest and all: no ring of 45 to 52 robots came up in any of them.
  Rings come in few lengths (the one of seed 1287 has 56 robots), so the
  rate goes down in steps, not little by little: 44 was no lucky pick,
  anything from 44 to 52 is the same hall.
- From 40 to 44 it falls to a sixtieth; 1,342 seeds say another digest.
  With 40, 13 of the 1,288 end with fewer than 100 robots stuck, one
  with a single robot.
- With 64, the limit where nothing is said, one seed still stands
  (97497: 877 robots, the first at frame 10,308, the same with 44): a
  ring longer than 64. So the hall as it is given is not free of it
  either, only rare: this one in 100,000, and that could be anything
  from one in 17,653 to one in 566,507.
- Two seeds (8723, 36031) have a robot stuck for a time and none at the
  end at every limit, 40 and 64 too: whatever holds that robot for
  1,000 frames is not a ring too long to go round.

`aws/summary.py` says these from the seeds' lines, `aws/compare.py`
holds a machine's lines against `laptop.txt` and another machine's.
One run of each; the servers' times are their own, with nothing else on
them. All the instances together about $44.

## The film and the page

```
build/warehouse/venv/bin/pip install pillow
build/warehouse/venv/bin/python examples/warehouse/film.py build/warehouse/film/warehouse.mp4
```

`film.py` makes a film of 2 minutes 13 seconds (1280 by 720, 18 MB; it
needs numpy, Pillow and ffmpeg). It plays the halls through `hall_env.py` and draws every picture
from the library's arrays, in `show.ent`'s colours, with what is shown
written under it: seed 1 and its frames' hashes, the table of digests,
the million seeds, seed 1287 from frame 11,000 on, back to where the
ring closes and that close up frame by frame, the seed beside itself
with rings of up to 64 and then under the four weights, the policies on
100,000 seeds, the four machines. The halls in it are runs named by
their seeds; the numbers on its cards are written into it from the
sections above, not measured by it. `only=scene` makes one scene. The
film is no file of the repository.

`tools/pages/warehouse` is a page that tells the same in words, with
the film, pictures from it and the tables, and `tools/pages/build.sh`
puts it into the site with `show.ent` beside it as a web page
(`warehouse/hall/`). A page's address gives the program its words, so
`hall/?robots=1000&seed=1287&ring=44&to=11700` opens the stuck run 68
frames before its ring closes. Tried in a headless Chromium: that hall
at frame 11,800 has brought 39,359 loads, as the window above; Page Up,
a frame back and J do there what they do here (the saved worlds are in
the page's memory, and gone with it). Not tried in a browser with a
screen, nor on a phone.

## The floor

x goes east and y south; an aisle at every third column, shelves
between; two lanes across at each end. `S` is a station, `C` a charger,
`#` shelves:

```
y = 0          . S . . . . . S . . . . .     the outer lane, eastwards
y = 1          . . . . . . . . . . . . .     the inner lane, westwards
y = 2 ..       . # # . # # . # # . # # .     aisles: an even one goes
               . # # . # # . # # . # # .     south, an odd one north
y = rows - 2   . . . . . . . . . . . . .     the inner lane, eastwards
y = rows - 1   . . . . . . C . . . . . C     the outer lane, westwards
```

Every way is one way: a lane its way, and between the lanes and into and
out of the aisles south at an even aisle's column and north at an odd
one's. A station is at the north end of every odd aisle, a charger at the
south end of every even one but the first. A robot stands in the lane
while it is served, and those behind it queue. Its next shelf is at most
six aisles from where it is, its station one of the nearest (by the
seed, or as it is ordered: From Python), as many to the east as to the
west, its charger the next aisle's to either side:
with errands all over the hall the lanes fill and nothing moves (tried:
10,000 robots, 401 aisles), and with stations and chargers more often to
the east the robots all ended up at the east end (1,000 robots: every
one of 96 seeds stood within 20,000 frames, whatever the ring limit).

## A frame

Each step is a `for` over the robots or the tiles whose result does not
depend on the order of its entities, which is what lets it run on many
threads and on the GPU and say the same:

1. `plan`: a robot that is standing counts down; one that has arrived
   takes its next errand; one that breaks down starts to stand; any other
   says which tile it wants, by `way`.
2. `rings`: robots that wait for one another in a ring (each wants the
   tile of the next, the last the first one's) are found: from what it
   wants a robot follows who stands there and what that one wants, up to
   64 tiles on (`ring=`).
3. `clear`, `claim`: every robot sends its number to the tile it wants,
   and the tile keeps the least (`min=`); a robot of a ring comes before
   any other.
4. `settle`: a robot goes if the tile kept its number and nobody stood
   there when the frame began; or, in a ring, if it kept its number: the
   one that stands there goes on as well.
5. `step`: those that go, go: the tile they leave and the one they enter
   are sent who stands there (`-=`, `+=`).
6. `hash`: the frame's hash, a sum over the robots, and how many of them
   are stuck.

A tile is an entity (`Spot`), found by its place in the buffer `Tiles`; a
robot is found by its number in `Bots`.

## What it is not

- The robots are points on a grid: no turning, no acceleration, no
  contact. The claim is about fleets, not about how one robot drives.
- A robot enters only a tile that was empty when the frame began (or goes
  round in a ring), so a queue moves at half speed.
- Rings of up to 64 go round; a longer one would stand for good. None was
  seen in 20,000 frames of 10,000 robots (seed 1), nor in 96 seeds of
  1,000. In an earlier hall (401 aisles of 200, 10,000 robots) rings of 8
  robots at the lanes stopped it within 6,000 frames without the rule,
  and rings of 20 by frame 2,000 with rings of up to 16.
- The same hashes were seen on one machine, built for one thread, for all
  and for its GPU. Other machines and other GPUs have not been tried with
  this program.
