# Making a program fast

Where a program's time goes, and what `ent build` can do about it. None of this
changes what a program computes. For the usual options see [tools.md](tools.md);
to have values found instead of searched for, see [indexes.md](indexes.md).

A good order: build with `--trace` and see what takes long; try `--parallel`; then
the rest of this page. A build for this machine's own processor is
`ENT_CFLAGS=-march=native ent build ...` (on Arm `-mcpu=native`).

`program` stands for the name of your program below: the trace of `hello` is in
`hello.trace.json`.

## Where the time goes: --trace

Where a program's time goes, `--trace` says: built so, it times each
system, schedule and sort of a relation, and each parallel loop with each
thread's time in it (`devices/trace.c`, at two calls a thread for a loop).
When it ends it says on stderr how long the thread that ran it spent in
parallel loops and how long on its own, and of each site its own time
(without what it called that was timed) and of a loop how much of it the
threads worked; after each schedule `main` runs, how many entities each
archetype has (where that changed); and it writes the timeline of every thread to
`program.trace.json` (`ENT_TRACE` says where instead), for
[ui.perfetto.dev](https://ui.perfetto.dev) to show. The city's epidemic
at a million people with tracing, on 24 threads: 4.74 s, of which the
thread that runs it is 2.97 s in parallel loops and 1.78 s on its own
(the setup of the city most of it), its threads working 50 to 70% of
most loops' time.

## Many threads: --parallel

`--parallel` runs the loops on threads of the program's own
(`devices/threads.c`); `--threads=openmp` takes the OpenMP runtime's in
their place (`ENT_THREADS` chooses where the option is not given), which
was the default until 30 December 2026. The loops are the same ones and
what the program computes is the same. A loop is cut in pieces; a thread takes the one it had the
last time, whose rows are often in its cache yet, and when it is free
again whichever is left; the thread that began it never waits for another
to arrive. A loop of more than 200 microseconds is cut finer, eight pieces
a thread, since cores are not all as fast nor all rows as much work.
How many threads a loop gets is found as the program runs: each loop is
timed on all its threads, then on 8, 4, 2 and 1 while fewer are not
slower, with what the program does on one thread after it, and runs on
the number that took least (where the loop is longer than 50
microseconds, fewer are tried only if its work would not take twice as
long on them); a loop over fewer than a million entities,
from 2048 on, is tried as the plain loop too. An entity whose body calls
a C function, or has a loop in it, counts as 33 (and 32 more for each
further one), as it has more to do: 200 entities with a long loop each
are tried, 30 are not, and there `--tune` says it. `OMP_NUM_THREADS`,
`OMP_PLACES` and `KMP_BLOCKTIME` are read as for OpenMP;
`ENT_THREADS_SAY=1` says as the program ends how many loops ran on how
many threads, and `ENT_THREADS_SAY=2` that of each loop, with its times; `ENT_THREADS_ARM=n` holds every loop to n.

The trying costs a program of few loop calls, and `--tune` takes it
away: run with `ENT_THREADS_PROFILE=file`, the program writes there what
each loop ran on most often, and `ent build --parallel --tune file` gives each loop that number from its first call, nothing
tried (`--tune` tells such a file from a trace by its first line). The
profile is of that run: a program built from it chooses nothing, and
built from the profile of another kind of run it may take up to twice as
long. The epidemic, a million people 100 days, `-march=native`: OpenMP
3.55 s, own threads 3.73, from their profile 3.53. `examples/analog`, a
maze of 39,600 memristor cells: the build for one core 10.5 s, OpenMP
11.4, own threads 5.9, from their profile 5.9; Pac-Man's maze of 640
cells, where there is little to share: one core 6.6 to 6.7 s, own
threads 7.1 to 7.5, from their profile 6.6 to 6.8. (Measured before the
changes of 30 December 2026.)

Against OpenMP's, on a laptop with 12 cores (4 fast, 8 slower) and 24
threads, 30 December 2026, medians of 3 to 11 runs, milliseconds; the
last column with the program's own threads while 12 other processes keep
a CPU busy each:

| Program | OpenMP | own | own, busy machine |
|---|---|---|---|
| warehouse, 100,000 robots, 150 frames | 858 | 275 | 884 |
| warehouse, 10,000 robots, 600 frames | 323 | 154 | 280 |
| warehouse, 500 robots, 5,000 frames | 110 | 109 | |
| dish of neurons, 1,024 | 624 | 102 | |
| dish of neurons, 300 | 28 | 14 | 32 |
| cars on a ring road (`flow.ent`) | 520 | 319 | |
| epidemic, 100,000 people | 350 | 281 | 691 |
| pond (`tools/pages/posters/inside`) | 128 | 120 | 242 |
| crowd, each with each (`examples/infer`) | 12,900 (10,800 to 13,200) | 9,900 (9,500 to 10,100) | |
| training a small network (`toy.ent`) | 406 | 418 | |
| LJ melt, 100 steps | 184 | 195 | 471 |
| bees, a year | 23 | 24 | |

Where they are behind, it is by what the trying costs once, some
milliseconds. OpenMP's threads wait for one another at the end of each
loop, so where other programs run too, one without a core holds up all:
the warehouse of 100,000 took 2,260 there, and the ring road was stopped
after 5 seconds.

On a Mac with an M4 Max, 12 threads on its 12 performance cores, the same day,
medians of 7 runs (the crowd's of 3, those of the busy machine of 3):

| Program | OpenMP | own | OpenMP, busy machine | own, busy machine |
|---|---|---|---|---|
| warehouse, 100,000 robots, 150 frames | 389 | 153 | 936 | 488 |
| warehouse, 10,000 robots, 600 frames | 309 | 86 | 393 | 198 |
| warehouse, 500 robots, 5,000 frames | 127 | 85 | | |
| dish of neurons, 1,024 | 442 | 94 | | |
| dish of neurons, 300 | 65 | 46 | 78 | 73 |
| cars on a ring road (`flow.ent`) | 627 | 289 | 1,124 | 465 |
| epidemic, 100,000 people | 404 | 229 | 742 | 566 |
| pond, 20,000 fish, 300 crumbs, 200 ticks | 337 | 327 | 854 | 675 |
| crowd, each with each (`examples/infer`) | 7,139 | 7,346 | | |
| training a small network (`toy.ent`) | 371 | 409 | | |
| LJ melt, 100 steps | 158 | 117 | 461 | 285 |
| bees, a year | 24 | 34 | | |

There a thread of the program's own without work looks for more for one
millisecond before it sleeps, elsewhere for five (`KMP_BLOCKTIME` says
otherwise). Until then it slept at once, as OpenMP's still do on a Mac, and
being woken takes longer than many loops: the dish of 1,024 took 211, the
500 robots 132. With five `toy.ent` took 473, where it took 407 with one.

### What one thread does alone

A `for` that destroys, spawns or moves entities runs on one thread, and with
it all else that is in its body. Where that is a long search (a `for` over
other entities, or over the rows of a buffer), `--parallel` says so where it
builds the program:

```text
pond.ent:63:7: remark: runs on one thread, as it destroys entities; the
search in line 65, through up to 20000 entities each time, would run on all
in a 'for' of its own, that keeps what it finds in a field for this one
```

So one `for` searches, on all cores, and a second one destroys. The pond of
`tools/pages/posters/inside` takes 0.59 s so, where it took 1.07. How long a
search is, it takes from the capacities. With `--tune` and a trace it goes by
the times: what took 5% of the run or more, also where something else holds
it to one thread (a proc called, say).
`--no-thread-remarks` leaves this out.

## By what a trace says: --tune

And what it says can choose: `ent build --tune program.trace.json`
builds each loop over entities (by its site in the trace: its place,
function and archetype) on many threads or on one as the trace says it
is worth (a call of 20 microseconds of its threads' time or more), and
deals a query's slices out to whichever thread is free where its threads
worked less than 90% of its time, in place of the rules that guess these
(a million entities, loops inside loops); and combines what a place
sends from a loop by groups on many threads from as many values on as
that took less for each value in the trace, one group after another
where fewer, where without it the program times both ways as it runs;
and makes a grid index anew (on many threads) from as many of its rows
out of order on as that took less than moving each down (both timed
where the traced program runs with `ENT_TRACE_EXPLORE=1`).
The same results; a loop on one thread is traced too, and how many
values were sent before each combining. The LJ melt on 12 threads 0.195
s, tuned 0.192; the epidemic 11.0 ms a day, tuned 10.7. See
`test/Integration/tune.test`.

## By what it does when it runs: --instrument and --profile

A program can be optimised by what it does when it runs (profile-guided):
built with `--instrument` it counts where it goes, every time it runs,
into `program.profile` in the folder it was built from; built again with
`--profile program.profile` LLVM inlines and lays out its code by those
counts. Trained on runs like the ones that matter, the city's epidemic
at a million people takes 1.68 s where it took 2.03 (1.94 without the
counts), a demo of Doom drawn tic by tic 289 ms where 354 (see
`bench/RESULTS.md`); beecs's colony, whose time is in loops already
inlined, as it did (`bench/beecs/RESULTS.md`).

## The map: ent map

What a program's world is and what its systems do to it, `tools/ent
map program.ent` shows (`--ent-world-map` writes it, `tools/map/ent_map.ent`
opens it): its archetypes, components and uniques; each system's reads
and writes, queries and changes; each schedule's runs with the stage
`--ent-schedule` would give them and why a run waits; and its entities'
lifecycle along `main`, as a MatrixWave (Zhao et al., CHI 2015): a
matrix for each run that changes an entity's state (an archetype with
which optional components of a lens are present), from the states the
entities had to those they have after it, born and gone among them,
turned by 45 degrees and up and down by turns as the paper draws them,
with a bar on each axis for how many changes come into a state and go
out of it, and on an axis only the states something comes into or goes
out of there, so the matrices grow and shrink along the wave (A shows
every state on every axis); the pointer on a cell says the run, the change and its line. Its other view
is the systems by what they touch: a row for each run of `main`'s
schedules (with its stage, and a dot where it has effects outside the
world), a column for each component, unique, relation and buffer and
the entities themselves, a cell where the run reads or writes it; the
pointer on a row says why it waits, on a cell which fields or presence.
A third is
where values come from: a value (a field of a component or unique, a
component's presence, the entities), each write that gives it one, with
the values that make it (followed back through the system's `if`s, loops
and calls; a proc's result is from outside) and those it depends on (the
conditions it is under, a query's `where` and `with`), and the writes it
goes into; a click on one goes to it, Backspace back. A fourth, with
`--trace` and a trace of a run of the program built with `--trace`
(`ENT_TRACE`, else `program.trace.json`), is how it ran: how many
entities each archetype had after each run of `main`'s schedules, how
long each run took, and each system, schedule and loop by its own time.
A fifth is the world's memory, which is laid out once when the world is
made: a treemap of its bytes, as disk space analyzers draw a disk, the
archetypes, uniques, relations, buffers, indexes, the queries' room for
what they send, event logs and the entity table, each archetype's
components and their fields as big as they are, what aligning each array
left as its padding (`--ent-memory-map`, as the lowering lays it out); a
click goes in, the secondary button out.
The lens is the
program's own components that it adds or removes, or those `--lens`
names; `-o` keeps the map (`--no-window`: only that).

## What the build does by itself

A big program is optimised whole and then made into machine code in
pieces, each on a core of its own (`ENT_PIECES=1`: in one piece;
`ENT_SPLIT=first`: shared out before it is optimised, which builds a big
program in two thirds of the time and runs it about a tenth slower). What
makes the world, which runs once, is not optimised. Before the program is
turned into LLVM's IR, what the lowering wrote more than once is written
once (`--cse`) and the world's columns are read and written by their
addresses (`--ent-lower-views`), which halves what LLVM gets for a
program with many archetypes.

The program's fns, systems and schedules are its own: internal to its
object, all but `main` and what the C linked with it names (the C is
built first, and what it leaves undefined is kept by its name). LLVM
then inlines a fn called from one place and weighs the others knowing
no copy need be kept: the epidemic at a million people takes 1.94 s
where it took 2.03, Doom's demo 349 ms where 361.

`tools/ent` runs [the compiler's steps](compiler.md) for a program and the modules it imports
(it fuses the systems of a schedule that can be, on one core as on all;
`--parallel` also stages them and runs them on all cores, `--gpu` runs
the `for`s of `gpu system`s on the machine's NVIDIA GPU (see
[`docs/gpu.md`](gpu.md)), `--keep dir` keeps the IR and the header). It finds the compiler in
`build/bin` and LLVM under `$LLVM_PREFIX`, `build/toolchain` or Homebrew.
A program that was built is kept (in `$ENT_CACHE`, else `~/.cache/ent`)
and not built again while its files, its modules', what implements them,
the compiler and the flags are the same: running it again starts at once.
`--no-cache` builds anew and keeps nothing. The suites of `ent test` are
kept the same way: their tests run every time, but are built again only
after a change (`--debug`, `--step` and `--coverage` always build).
