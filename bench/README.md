# Benchmarks

Commands are run from the root of the repository. The results are in
[RESULTS.md](RESULTS.md). (Until 2026-10-01 the language was called ecs-lang,
with an `ecs` dialect and `ecs_` names in generated C: results from before
keep the old names.)

`bench/run.py` builds every variant of the example (per-system loops,
parallel stages, parallel entity loops, fused, fused with parallel entity
loops, and hand-written C with and without `restrict`), runs each
measurement in its own process, round-robin over sizes and variants, and
checks that all variants produce the same checksum.

```sh
python3 bench/run.py                    # OpenMP runtime defaults
python3 bench/run.py --blocktime 200    # keep OpenMP workers spinning
```

The scripts take the toolchain from `LLVM_PREFIX` (default: Homebrew's),
so on Linux: `LLVM_PREFIX=$PWD/build/toolchain/.pixi/envs/default python3
bench/run.py`.
Every binary is built for the machine's own instruction set
(`-march=native`, on Arm `-mcpu=native`); `BENCH_CFLAGS` gives other flags
instead (`BENCH_CFLAGS=` for a baseline build, on x86 SSE2; results before
2026-10-06 are baseline unless they say native). On a CPU with two kinds
of cores,
pin the run (`taskset -c 2 python3 bench/run.py`, or `OMP_PLACES=cores
OMP_PROC_BIND=close` for the parallel variants): unpinned, spreads reached
60% on a Ryzen AI 9 HX 370.

`bench/river/run.py` runs the river network (`examples/river.ent`, a sum
down a tree from its leaves) against hand-written C, per size and shape of
the tree; `bench/river/edges.py` runs edge loops over the same tree, kept
as a tree and as a table of edges. `bench/scene/run.py` runs a scene
graph placed by a cascading `for` every step against the same `for` made
reactive.

`bench/snn/run.py` runs the spiking network (`examples/snn.ent` pushing,
`examples/snn_pull.ent` gathering, sequential and parallel) against
hand-written C over compressed rows (push, pull, pull with OpenMP), per
network size and firing rate.

`bench/mojo/run.py` runs the device in Mojo that computes on the GPU
(`examples/mojo/gpujob.ent`: rows go out, the ticks go on, the answers come
in as entities some ticks later) against the same Collatz chains over
entities on the CPU, and stops unless all give the same steps. On an RTX
4050 (45 W, driver 610.57) and a Ryzen AI 9 HX 370, on mains, native, one
thread on a Zen 5 core, medians of 7 processes, in ms:

| Rows | GPU, first job | GPU, warm | CPU, 1 thread | CPU, all threads |
|---|---|---|---|---|
| 100,000 | 190-196 | 0.9 | 6.8 | 6.8 (too few to go parallel) |
| 1,000,000 | 134 | 9.3 | 83 | 6.7 |
| 4,000,000 | 165-169 | 36 | 364 | 29 |

So warm it is 7 to 10 times one thread, but all threads beat it from 1M
rows on, by 1.4 and 1.2 times. What the GPU buys there is not the time of
the job but that the ticks go on during it. The first job opens the GPU and loads the kernel, on the device's own thread,
and the ticks go on through that. What the ticks pay, by part of a job:

| Rows | Fill `Starts` | `send` | `collect` (take, spawn) | Read, destroy |
|---|---|---|---|---|
| 1,000,000 | 0.28 | 1.3 | 3.9 | 1.5 |
| 4,000,000 | 1.2 | 3.6 | 16 | 5.8 |

The rest of the job costs them next to nothing. A tick that runs free is
23 ns without a job and 110 to 145 ns with one out (with the clock
readings of the bench in it), and the worst of those ticks was under 60
us, but for one of 2.7 ms in the first process of a run. The cost that is
left is the arrival, all of it in one tick. A program with the device
starts in 4.4 ms, against 0.5 without.

Homebrew's `libomp` defaults to `KMP_BLOCKTIME=0` with a passive wait
policy, so workers sleep after every parallel region; an empty region costs
about 35 us with 12 threads on an M4 Max, and about 1.7 us with
`KMP_BLOCKTIME=200`. Check that the machine is otherwise idle before
trusting a run. With conda-forge's `libomp` on
Linux `--blocktime 200` made no measurable difference, and forks were as
cheap by default as on the Mac with it. Results, with the conditions they were taken under, are in
`bench/RESULTS.md`.
