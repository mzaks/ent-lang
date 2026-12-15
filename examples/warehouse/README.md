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
first lines say what it may be given (`name=number`, in any order).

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
  anything is undone. A world of 1,000 robots is a file of 14.6 MB (the
  floor's tiles are most of it; nothing is packed), so 20 of them for
  this run.
- A world saved by one build is read by another: saved on the GPU, gone
  on from on one thread, and the other way, to the same digest
  (`test/Integration/warehouse_gpu.test`).
- The ring limit is an argument so that there is something to find: the
  failure is real (a longer ring does stand) but the rate of it was
  chosen, by the limit of 44. With the limit of 64 no stuck run has been
  found, in 96 seeds of 1,000 robots.
- `when.py` knows what it is looking for (a ring); `diff.py` compares the
  robots alone, not the tiles or the tallies.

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
six aisles from where it is, its station one of the nearest, as many to
the east as to the west, its charger the next aisle's to either side:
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
