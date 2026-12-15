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
./warehouse 100000 1000 1 500        # robots, frames, seed, say every
./warehouse-all 100000 1000 1 500
./warehouse-gpu 100000 1000 1 500
```

```
frame 500: hash 13839802862778748708 digest 10543128219284846420, 125362 brought, 43614759 moves
frame 1000: hash 2698399477208067358 digest 9481688298528304297, 293516 brought, 83177532 moves
100000 robots, 10001 aisles of 100, seed 1: 1000 frames
338467 fetched, 293516 brought, 22089 charged, 11613 broke down, 83177532 moves
digest 9481688298528304297
```

On a Ryzen AI 9 HX 370 with an RTX 4050, on mains, one run each
(2026-12-15), those 1,000 frames of 100,000 robots took 20.6 s on one
thread, 6.8 s on all (built with `ENT_CFLAGS=-march=native`) and 0.66 s
on the GPU.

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
six aisles from where it is, its station the nearest or one two aisles to
either side: with errands all over the hall the lanes fill and nothing
moves (tried: 10,000 robots, 401 aisles).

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
   64 tiles on.
3. `clear`, `claim`: every robot sends its number to the tile it wants,
   and the tile keeps the least (`min=`); a robot of a ring comes before
   any other.
4. `settle`: a robot goes if the tile kept its number and nobody stood
   there when the frame began; or, in a ring, if it kept its number: the
   one that stands there goes on as well.
5. `step`: those that go, go: the tile they leave and the one they enter
   are sent who stands there (`-=`, `+=`).
6. `hash`: the frame's hash, a sum over the robots.

A tile is an entity (`Spot`), found by its place in the buffer `Tiles`; a
robot is found by its number in `Bots`.

## What it is not

- The robots are points on a grid: no turning, no acceleration, no
  contact. The claim is about fleets, not about how one robot drives.
- A robot enters only a tile that was empty when the frame began (or goes
  round in a ring), so a queue moves at half speed.
- Rings of up to 64 go round; a longer one would stand for good. None was
  seen in 20,000 frames of 10,000 robots (seed 1). In an earlier hall
  (401 aisles of 200, 10,000 robots) rings of 8 robots at the lanes
  stopped it within 6,000 frames without the rule, and rings of 20 by
  frame 2,000 with rings of up to 16.
- The same hashes were seen on one machine, built for one thread, for all
  and for its GPU. Other machines and other GPUs have not been tried with
  this program.
