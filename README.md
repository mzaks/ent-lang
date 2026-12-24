# <img src="docs/ent-lang.svg" alt="" width="48" align="top"> ent-lang

[![tests](https://github.com/mzaks/ent-lang/actions/workflows/tests.yml/badge.svg)](https://github.com/mzaks/ent-lang/actions/workflows/tests.yml)

A research language built on the Entity Component System pattern; the name
reads as *Ent*-ity plus *lang*, and as German "entlang" ("along"): systems
run along the entities their queries match. Programs are written in `.ent` files and
compiled through an MLIR dialect (`ent`). (Until 2026-10-01 it was called ecs-lang, with
an `ecs` dialect and `ecs_` names in generated C; `bench/RESULTS.md` keeps
the old names for results taken before.)

How it came to be, from the first commit to v0.1, is told in the
[devlog](docs/devlog/README.md).

## Install

There are SDKs for Linux (x86-64) and Macs with Apple's chips. With the
[installer, SDK archive and checksum](packaging/QUICKSTART.md) of a
[release](https://github.com/mzaks/ent-lang/releases) in one directory, run

```sh
python3 install.py ent-lang-*.tar.gz
export PATH="$HOME/.local/bin:$PATH"
ent new playground --template bounce
cd playground
ent check
ent run
```

The archive includes the Ent compiler, language server, LLVM tools, standard
modules and static raylib. It still uses Python 3 and the host C/C++ toolchain.
See [building the SDK](packaging/README.md) to create and test an archive.

## Build

Requires Homebrew's `llvm@22` (tested with 22.1.8, which ships MLIR, FileCheck
and `mlir-runner`), `libomp` for programs built with `--parallel`, and CMake. `lit` lives in a local venv.

```sh
python3 -m venv .venv && .venv/bin/pip install lit
cmake -S . -B build -DMLIR_DIR=/opt/homebrew/opt/llvm@22/lib/cmake/mlir \
      -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j
cmake --build build --target check-ent
build/bin/ent-opt examples/integrate.mlir
```

On Linux any LLVM 22 that ships MLIR and its CMake files will do. Where the
distribution packages none (Arch packages LLVM without MLIR), conda-forge
has it; with [pixi](https://pixi.sh), into the ignored `build/`:

```sh
mkdir -p build/toolchain && cd build/toolchain
pixi init . -c conda-forge
pixi add mlir=22.1.8 llvmdev=22.1.8 clang=22.1.8 clangxx=22.1.8 \
         llvm-openmp=22.1.8 lld=22.1.8 lit ninja
cd ../..
LLVM=$PWD/build/toolchain/.pixi/envs/default
# conda-forge's LLVM leaves out the test tools; the distribution's llvm
# package (same major version) has them.
for t in FileCheck not count split-file; do ln -s /usr/bin/$t $LLVM/bin/; done
cmake -S . -B build -G Ninja -DCMAKE_MAKE_PROGRAM=$LLVM/bin/ninja \
      -DMLIR_DIR=$LLVM/lib/cmake/mlir -DLLVM_DIR=$LLVM/lib/cmake/llvm \
      -DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++ \
      -DENT_LIT=$LLVM/bin/lit -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build
cmake --build build --target check-ent
```

`ent-opt` and `ent-translate` are compiled with the system's clang against
the environment's libraries; the tests and benchmarks compile with the
environment's clang. Tested on Arch Linux, x86-64. Removing `build/`
removes the toolchain with it. Below, set `LLVM` to that prefix instead of
Homebrew's.

On every push to `main` and every pull request GitHub builds the compiler and
runs the tests on Ubuntu 24.04 ([workflow](.github/workflows/tests.yml), its
steps in [ci.sh](.github/ci.sh)). On a Mac it does so once a
week and for releases ([workflow](.github/workflows/tests-mac.yml)). Tests that need a GPU, Mojo, Goose,
Emscripten, the CL SDK, a keyring or a game's own files are skipped there: run
those here.

Run the toy simulation: generate the world's C header, lower the program
with fused, parallel entity loops, and link it with its C host and the
OpenMP runtime. Drop `parallel-entities`, `--convert-scf-to-openmp` and the
OpenMP flags for a sequential build.

```sh
LLVM=/opt/homebrew/opt/llvm
build/bin/ent-translate --ent-to-c-header examples/integrate.mlir \
    -o /tmp/integrate_world.h
build/bin/ent-opt examples/integrate.mlir \
    "--ent-lower-to-loops=fuse-systems=1 parallel-entities=1" --symbol-dce \
    --convert-scf-to-openmp --canonicalize --ent-omp-nowait \
    --convert-scf-to-cf --convert-to-llvm --reconcile-unrealized-casts \
  | $LLVM/bin/mlir-translate --mlir-to-llvmir -o /tmp/integrate.ll
$LLVM/bin/clang -O2 -Wno-override-module -I/tmp /tmp/integrate.ll \
    examples/host/integrate_main.c -L$LLVM/lib -lomp -Wl,-rpath,$LLVM/lib \
    -o /tmp/integrate && /tmp/integrate
```

Inspect the analysis behind the schedule:

```sh
build/bin/ent-opt examples/integrate.mlir --ent-print-access -o /dev/null
build/bin/ent-opt examples/integrate.mlir --ent-schedule=explain=1
```

## API reference

Use `ent doc` to explore the devices and libraries bundled with your SDK.
From a checkout, use `tools/ent doc`. Only Python is needed.

```sh
ent doc                         # list modules
ent doc console                 # read the module example and declarations
ent doc console::Print          # look up a component and its source location
ent doc --search circle         # search names, signatures and comments
ent doc --html reference.html   # generate a searchable offline reference
```

Open `reference.html` in a browser. Press `/` to search or select a module
and follow a symbol link such as `#window::circle`. The SDK includes
a generated `api.html`. Links to the source open the main branch on GitHub.

The generator reads the top-level `.ent` files in [devices](devices) and
[lib](lib). Start declarations in column one. Put module notes and examples
in the opening `//` comment block. Leave a blank line after it, then use
`//` comments immediately above each declaration to document individual
symbols. The reference includes helper declarations as well as entry points.

## Writing ent-lang

Programs are written in `.ent` files and imported into the dialect below
with `ent-translate --import-ent`; the syntax is described in
[`docs/syntax.md`](docs/syntax.md), and `examples/*.ent` are the examples
written that way (the integration tests run both forms and expect the same
output; `examples/filters.ent`, for filters, `has` and `run_if`,
`examples/snn*.ent`, for relations, and `examples/orrery.ent`,
`examples/river.ent` and `lib/layout.ent`, for trees, exist only in
ent-lang):

```
component Position { x: f32 }
component Velocity { dx: f32 } capacity 64

system fly(dt: f32) {
  for p: mut Position, v: Velocity {
    p.x += v.dx * dt
  }
}

schedule frame(dt: f32) { fly(dt) }
```

```sh
build/bin/ent-translate --import-ent examples/bullets.ent -o /tmp/bullets.mlir
build/bin/ent-translate --ent-to-c-header /tmp/bullets.mlir \
    -o /tmp/bullets_world.h
build/bin/ent-opt /tmp/bullets.mlir --ent-lower-to-loops ...  # as below
```

## A program of its own

```
import console
import clock

system greet() {
  spawn { Print { line: "hello from frame {Time.frame}" } }
}

schedule frame() { tick()  greet()  write()  clear() }

main {
  loop { frame() } until Time.frame == 5
}
```

```sh
tools/ent check examples/hello.ent
tools/ent run examples/hello.ent       # or: tools/ent build ... -o hello
```

`ent check [file.ent] [-I dir]` checks the current `main.ent` by default.
It runs the language server's compiler checks, including scheduling and
capacity checks. It exits with status 1 for errors and 0 for warnings alone.
The checker and editor can report several independent errors at once.
They try up to eight parses, stopping early when the boundary of a failed
statement or declaration is unclear. Fix the earliest error and recheck
to uncover any remaining issues. Files without `main` are checked as modules.
Use `ent build` to also compile and link native code. Pass `-I` for any
extra module directories the editor found by searching the workspace.

### Native tests

Put tests in a `*_test.ent` file. Each case runs in a fresh process with
its own world. A case must execute at least one boolean assertion.

```ent
fn square(n: i32) -> i32 { n * n }

test "square handles negative input" {
  assert square(-4) == 16
}
```

```sh
ent test                     # discover tests under the current directory
ent test --list              # list test names
ent test --coverage          # show missed lines and conditional outcomes
ent test --watch             # rerun affected suites as files change
ent test --filter negative   # run matching tests
ent test path/to/file.ent    # run one file
```

From a checkout, run `tools/ent test examples/testing` to try
[the motion tests](examples/testing/motion_test.ent). They use a function,
a prefab, a procedure and a query. The final case uses `given`, `when` and
`then` to run a system and a schedule. See [test syntax](docs/syntax.md#tests)
for execution rules and current limitations.

### Property tests

Use `property` to run a scenario with different inputs. For example,
[the movement property](examples/testing/reversal_test.ent) generates
a position, speed and time step, then checks that reversing the movement
returns the ball to its starting point. The [team scoring property](examples/testing/teams_test.ent)
uses a `generator proc` to create players with different tags and
`any(entity, red, blue)` to assign them to teams.

```sh
tools/ent test --properties-only --seed 42 --cases 100 examples/testing
```

A failing assertion triggers [shrinking](docs/syntax.md#shrinking-counterexamples).
The runner prints the reduced inputs and a replay command. Use `--no-shrink`
to inspect the original failure. See
[property tests](docs/syntax.md#property-tests) for bounds and replay options.

### Debugging programs

Use the [native debugger in Zed or VS Code](editors/README.md#native-debugging-in-zed-and-vs-code)
for gutter breakpoints, call stacks and Watch. Try **Ent: Motion Test**
with a breakpoint on line 8 of `examples/testing/motion.ent`. Expand
`current` → `motion.Position` → `x` in Locals or add `p.x` to Watch.
Set the [breakpoint condition](editors/README.md#conditional-breakpoints)
to `p.x > 3` to stop only on the second update.

Run a saved file containing `main` with the native debugger.

```sh
tools/ent run --debug examples/hello.ent
```

At the first `Before schedule` prompt, type `world` to see
`clock.Time.frame = 0`. Type `s` to enter the clock system, then `n` to
finish the schedule. Type `world` again to see frame 1. Use `c` to run
the remaining frames or `q` to stop the program immediately.

In Zed, choose **Ent: debug program** beside `main`. In VS Code, choose
**Debug Program** above `main`. Both use the integrated terminal and the
[same inspection commands](docs/syntax.md#debugging-programs).

To stop at the first print statement, run
`tools/ent run --break 14 examples/hello.ent` or choose **Debug Program to
Cursor** on that line in your editor. Type `locals` to inspect `late` and
`c` to stop there again on the next frame. See [source breakpoints](docs/syntax.md#source-breakpoints)
for imported files and tests.

### Debugging tests

Run `ent test --debug` to pause on a failed check. Use `--step` to pause
before and after each explicit `run` and at each assertion.

```sh
tools/ent test --step --filter "two half steps" examples/testing/motion_test.ent
```

At the first prompt, enter `entities Position` to see the ball at `x=2`.
Enter `n` and then `entity 0` to see `x=5` after the system runs. Enter
`n` twice and inspect `entity 0` again to see `x=8` after the schedule.
Enter `c` to finish the case.

To see the update itself, start again and type `s` twice at the first
prompt. The debugger stops before `p.x += distance(v.dx, dt)` in
`motion.ent`. Type `locals` to see `dt`, `p` and `v`. Use `print p` for the
position or `current` for the whole ball, then `n` to finish the run.
Use `--step-into` instead of `--step` to start inside setup
procedures such as `make_ball`. See the [debugger commands](docs/syntax.md#debugging-tests).

### Watch mode

Run `ent test --watch` while editing. Each save reruns the affected test
files. For a live coverage view in Zed or VS Code, run
`ent test --watch --editor-coverage` from the workspace root.
See [watch mode](docs/syntax.md#watch-mode) for scope and options.

### Line coverage

Run `tools/ent test --coverage examples/testing` to see which lines the
selected tests reach. In Zed or VS Code, choose **Coverage for Test File**
or **Coverage for Project** to highlight missed lines. See
[line coverage](docs/syntax.md#line-coverage) for JSON reports and scope.

### Continuous integration

```sh
ent test --min-coverage 85 --min-branch-coverage 75 --report-junit results.xml
ent mutate --min-score 80
```

See [CI reporting and thresholds](docs/syntax.md#continuous-integration) for
how coverage and mutation scores affect the exit status.

### Mutation testing

Run `tools/ent mutate --list examples/testing` to preview changes, then
`tools/ent mutate examples/testing` to see which tests detect them.
The baseline tracks which tests and property trials reach each change.
Only those cases run again. A surviving change can reveal an untested
boundary or a missing assertion.
See [mutation testing](docs/syntax.md#mutation-testing) for options.

### Formatting

`ent fmt` formats `main.ent` in place. You can also name individual files.

```sh
ent fmt --stdout main.ent       # preview the result
ent fmt main.ent physics.ent    # update both files
ent fmt --check *.ent           # list files that need formatting for CI
ent fmt - < main.ent            # read stdin and write stdout
```

The formatter uses two spaces per level, normalizes spacing and removes
trailing whitespace. It keeps comments, string contents and line breaks
within the program. It checks that formatting preserves the token sequence.
Unmatched delimiters or incomplete literals stop formatting before any
files are written. `--check` exits with status 1 when changes are needed.
Use `ent check` separately to catch compiler errors.

### Building and running

`tools/ent` runs the steps below for a program and the modules it imports
(it fuses the systems of a schedule that can be, on one core as on all;
`--parallel` also stages them and runs them on all cores, `--gpu` runs
the `for`s of `gpu system`s on the machine's NVIDIA GPU (see
[`docs/gpu.md`](docs/gpu.md)), `--keep dir` keeps the IR and the header). It finds the compiler in
`build/bin` and LLVM under `$LLVM_PREFIX`, `build/toolchain` or Homebrew.
A program that was built is kept (in `$ENT_CACHE`, else `~/.cache/ent`)
and not built again while its files, its modules', what implements them,
the compiler and the flags are the same: running it again starts at once.
`--no-cache` builds anew and keeps nothing. The suites of `ent test` are
kept the same way: their tests run every time, but are built again only
after a change (`--debug`, `--step` and `--coverage` always build).

A program can be optimised by what it does when it runs (profile-guided):
built with `--instrument` it counts where it goes, every time it runs,
into `program.profile` in the folder it was built from; built again with
`--profile program.profile` LLVM inlines and lays out its code by those
counts. Trained on runs like the ones that matter, the city's epidemic
at a million people takes 1.68 s where it took 2.03 (1.94 without the
counts), a demo of Doom drawn tic by tic 289 ms where 354 (see
`bench/RESULTS.md`); beecs's colony, whose time is in loops already
inlined, as it did (`bench/beecs/RESULTS.md`).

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

`--parallel --threads=ent` runs the loops on threads of the program's
own (`devices/threads.c`) in place of the OpenMP runtime's
(`--threads=openmp`, the default; `ENT_THREADS` chooses where the option
is not given). The loops are the same ones and what the program computes
is the same. A loop is cut in pieces and whichever thread is free takes
the next; the thread that began it never waits for another to arrive.
How many threads a loop gets is found as the program runs: each loop is
timed on all its threads, then on 8, 4, 2 and 1 while fewer are not
slower, with what the program does on one thread after it, and runs on
the number that took least; a loop over fewer than a million entities,
from 2048 on, is tried as the plain loop too. `OMP_NUM_THREADS`,
`OMP_PLACES` and `KMP_BLOCKTIME` are read as for OpenMP;
`ENT_THREADS_SAY=1` says as the program ends how many loops ran on how
many threads, `ENT_THREADS_ARM=n` holds every loop to n.

The trying costs a program of few loop calls, and `--tune` takes it
away: run with `ENT_THREADS_PROFILE=file`, the program writes there what
each loop ran on most often, and `ent build --parallel --threads=ent
--tune file` gives each loop that number from its first call, nothing
tried (`--tune` tells such a file from a trace by its first line). The
profile is of that run: a program built from it chooses nothing, and
built from the profile of another kind of run it may take up to twice as
long. The epidemic, a million people 100 days, `-march=native`: OpenMP
3.55 s, own threads 3.73, from their profile 3.53. `examples/analog`, a
maze of 39,600 memristor cells: the build for one core 10.5 s, OpenMP
11.4, own threads 5.9, from their profile 5.9; Pac-Man's maze of 640
cells, where there is little to share: one core 6.6 to 6.7 s, own
threads 7.1 to 7.5, from their profile 6.6 to 6.8.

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

A program with a `main` needs no C host: the compiler emits C's `main`,
which creates the world and runs the schedules as `main` says, after the
statements of `world`, the state the program starts with. What the
language cannot do itself (input, output, the time) is an `extern proc`,
and a computation better written in C an `extern fn`: functions
implemented in C that systems call with values. They never get the world,
so everything that reads or writes it is ent-lang, and checked. A `fn`
with a body is the same kind of function written in ent-lang:

```
extern proc put(line: text[126])
extern proc wait_until(due: f64) -> f64
extern fn noise(x: f32, y: f32) -> f32
fn square(x: f32) -> f32 { x * x }

system write() {
  for p: Print { put(p.line) }
}
```

An `extern system` is the older, wider door: a system declared in
ent-lang, with its access, and implemented in C against the generated
header, working on the world itself. The compiler takes its declared
access on trust. `examples/bullets_main.ent` is the bullets example that
way; its one extern system prints the result
(`examples/extern/bullets_report.c`).

```
world {
  for i in 0..2 {
    spawn {
      Position { x: i as f32 * 100.0 },
      Cooldown { seconds: i as f32 * 0.5, period: 1.0 }
    }
  }
}

extern system report() reads Position, Cooldown, Lifetime

schedule finish() { report() }

main {
  loop { frame(0.25) } until Clock.frame == 8
  finish()
}
```

```sh
build/bin/ent-translate --import-ent examples/bullets_main.ent -o /tmp/bm.mlir
build/bin/ent-translate --ent-to-c-header /tmp/bm.mlir \
    -o /tmp/bullets_main_world.h
build/bin/ent-opt /tmp/bm.mlir --ent-lower-to-loops --convert-scf-to-cf \
    --convert-to-llvm --reconcile-unrealized-casts \
  | $LLVM/bin/mlir-translate --mlir-to-llvmir -o /tmp/bm.ll
$LLVM/bin/clang -O2 -Wno-override-module -I/tmp /tmp/bm.ll \
    examples/extern/bullets_report.c -o /tmp/bm && /tmp/bm
```

A program may be several files: `import clock` loads `clock.ent`, found
next to the importing file or in an `-I` directory, and puts what it
declares in scope (`clock::Time` where two modules declare a `Time`). The
whole program is still compiled as one closed world; see
[`docs/syntax.md`](docs/syntax.md).

A device is a module that touches the outside: its systems in
`name.ent`, and in `name.c` next to it the extern procs and fns they
call, which `tools/ent` compiles against the declarations generated for
them (`ent_extern.h`, which has no world in it). Instead of `name.c` it
may be `name.cpp`, an object or archive (`name.o`, `name.a`), or a command
that builds one (`name.build`), so a device can be written in any language
that defines C functions; see [`docs/syntax.md`](docs/syntax.md). Four
come with the compiler, in `devices/`, and two more that need
[raylib](https://www.raylib.com) installed:

- `text`: what keeps the bytes of a `text` without a capacity, of any
  length; a module that has one imports it (`docs/syntax.md`, Text).
- `math`: `sqrt`, `sin`, `cos`, `atan2`, `floor`, `pow` and the like from
  the machine's math library, and `abs`, `clamp`, `lerp`, `length`, `pi()`
  and more written in ent-lang on top. All are fns, for `f32` by their
  plain name and for `f64` with `64` at its end.

- `console`: a program prints a line by spawning `Print { line: "..." }`;
  `write()` puts the pending lines out in order, `clear()` takes them
  away.
- `clock`: `tick()`, once a frame, sets `Time.now` (seconds since the
  first tick), `Time.dt` and `Time.frame`, and waits for the next frame if
  `FrameRate` is set.

- `window`: a window to draw in, with the keys and the mouse.
  `begin()` opens it, fills `Window`, `Mouse` and `Keys` and clears the
  picture; systems then draw with `rect`, `circle`, `sector`, `line`, `quad`,
  `label` and `paragraph` (colours are `0xRRGGBB`); `present()` shows the frame and holds
  `Window.fps`. The window can be given another size by the user
  (`Window.resizable`) and fills the screen while `Window.fullscreen`
  says so; `Window.width` and `Window.height` are what it is, every
  frame, in points that are as big on every screen. `Window.zoom` draws
  everything so many times as big, and `resize_window` gives the window
  another size. `examples/bounce.ent` is a program with it:
  `tools/ent run examples/bounce.ent`; `examples/orrery.ent` has moons
  around planets around a sun, each placed from where the body it circles
  is; `examples/layout_demo.ent` is a window of boxes inside boxes, laid
  out by the library `lib/layout.ent` (the modules in `lib/` are found
  without `-I`, as the devices are), which sizes and places boxes
  as Clay does (fixed, fit, grow and percent sizes with limits, padding,
  gaps, alignment, ratios, boxes that float, clip and scroll, boxes that
  are in a box but not in its row), for the window as big as it is, in
  reactive `for`s along a tree whose children are in an order, each
  running only where something it reads changed;
  `lib/layout_window.ent` measures the texts, draws (rounded
  corners, borders, pictures, colours that let what is under them show,
  a colour laid on a box and all that is in it), moves what scrolls with
  the wheel or the pointer, takes boxes from where and what they were to
  where and what they are to be in so many seconds (`Transition`: place,
  size, colours, corners and border, each or not; with where a new box
  comes from and where one that goes away goes, which takes no room
  while it does and is drawn under, among or over the others there; how far along it is at each moment is a fn the
  `Transition` names, the library's or the program's), calls a proc of
  the program's for a box the program draws itself (`Custom`), lists
  the boxes in a panel (`Inspector`), and offers all the steps as one
  schedule, `ui`:
  `tools/ent run examples/layout_demo.ent`;
  `examples/clay` has three of Clay's own examples written with it: its
  video demo (documents picked from a list, a menu that drops down), its
  transitions (boxes that are shuffled, removed, added and given other
  colours, each on its way to where it now is) and its side bar with a
  container that scrolls (pictures, boxes that float, a list of a hundred
  texts, a bar that is dragged):
  `tools/ent run examples/clay/video_demo.ent`; `examples/markdown_view.ent`
  shows a Markdown file as a page (`lib/markdown.ent` reads it into blocks
  and runs, `lib/markdown_window.ent` sets them in lines as wide as the
  window: headings, lists, quotes, code, tables, pictures, links that go
  to their headings, search): `tools/ent run examples/markdown_view.ent --
  README.md`; `lib/pairs.ent` reads lines of names and values
  ("host = example.org", "Accept: text/html") as rows, some of them off
  ("#host = ..."), and sets, adds or takes out one with every other byte
  of the text as it was (comments, blank lines, the order): for a table
  of them that edits the text under it; `examples/swarm/swarm.ent` is a shoot-'em-up on a field bigger than
  the window with foes, shots and sparks in their hundreds of thousands
  (its B key fills the field to what it holds; `bench/swarm/run.py`
  plays it by itself and says how long a frame takes), all of them drawn
  with one call (rows of a buffer the window is handed), with music that
  follows the game: `tools/ent run --parallel -I examples
  examples/swarm/swarm.ent`; `examples/towers.ent` is a tower defence game (bars of the layout
  library around a board that is drawn into the box between them; towers
  that look at the foes with a `for` inside their own, and send what
  they do to the one they pick; two maps, each one's road a table that
  a fn gives as a value): `tools/ent run
  examples/towers.ent`; `examples/snake.ent` is snake on a board as big as fits in the
  window, each piece of the snake an entity that stays for so many more
  steps; and `examples/pacman.ent` is a whole game: the maze is a text that fns read, the pellets and ghosts are
  entities, ways, modes and the game's state are enums, and the only C is
  that of the devices and the math module. A module's `name.link` names the
  libraries it needs (`-lraylib`).

  A font, a picture or a sound file is named by its path from where the
  program was started, or else from the folder its source is in or that
  of a module it imports (`ent run`), or the program itself (`ent
  build`): a program and a module find the files next to them wherever
  the program is run from (`devices/ent_files.h`). A built program also
  knows the folders it was built from and looks there last, so it runs
  on the machine it was built on as it is. `ent build --portable` leaves
  them out, for a program to give to others (they are this machine's). The files a program
  needs are declared where they are used (`asset face = "name.ttf"`, or
  `asset walk = "walk/*.png"` for a list of all there are; checked when
  it is built): `ent build` copies them to where it writes the
  program, and `ent build --embed` puts them into the program itself,
  which is then one file to take along. `ent build --windows` makes
  the program for 64-bit Windows on Linux, an `.exe`, with llvm-mingw's
  clang (`x86_64-w64-mingw32-clang` on the PATH) and raylib built for
  Windows; with `--parallel` it needs llvm-mingw's `libomp.dll` next to
  it. `ent run --windows` starts it with Wine. `ent build --web -o
  name.html` makes a web page of the program: `name.html`, `.js` and
  `.wasm`, WebAssembly on one thread, its window the page's canvas and
  its files in the page, to open through a web server (any that serves
  files: `python3 -m http.server`). It needs Emscripten (`emcc` on the
  PATH, or the Emscripten SDK in `build/emsdk`) and raylib built for
  the web (`make PLATFORM=PLATFORM_WEB` in raylib's `src`, at
  `build/raylib/src` or `ENT_RAYLIB_WEB`); `-o name.js` gives a program
  for Node.js. The words the program is started with (the console's
  `argument`) are on a page those of its address, the parts of the
  query between `&`: `name.html?robots=1000&seed=7`. Its frames are the browser's (60 a second, or as
  `Window.fps` says). Its keys are the program's: F1 to F10 do
  not reload, find or go to the address bar, nor / and ' find in
  Firefox (F11, F12 and keys with Ctrl, Alt or Cmd stay the
  browser's), and in the browser's full screen Chrome gives it Escape
  too (held, Escape leaves). A web page has at most 4 GB, the world in it:
  `--capacity Name=N` gives a component or buffer another capacity
  without changing the program (as `capacity Name N` after it would),
  and a world over 3 GB is not built for the web. The window fills the
  browser's tab; on a phone or a tablet `--touch-keys arrows,Enter,A:park`
  (`arrows` or `wasd` for a pad of four, Up, Down, Left, Right, Enter,
  Space, Escape, Tab, Shift, Backspace, A to Z, 0 to 9; after a colon
  what the key's button says) draws keys under it that press the
  program's own. A font file is checked before it is used (its
  tables are all there and add up to their sums): a damaged one is no
  font, and said so.

- `sound`: a program makes a sound by spawning a `Tone { pitch, to,
  seconds, after, volume, wave }`, made up on the spot (a square,
  triangle or sine wave or a hiss, sliding from one pitch to another), or
  a `Sample { file, volume }`, a sound file; `play()`, once a frame,
  starts what is pending. `Sound.volume` and `Sound.off` are for
  everything. `examples/pacman.ent` has its tune and noises from it,
  without a file.

All keep their state in the world, and their logic in ent-lang: their C is
`put` and `flush` for the console, `wait_until` for the clock, for the
window one small function for each call into raylib, and for sound `tone`
and `sample`.

## In an editor

For VS Code, [install the VSIX](editors/README.md#vs-code) alongside the
SDK. Open a saved `.ent` file, press Ctrl+Space for names in scope, type `.` after a
query binding for its fields, or use **Format Document** to format the file.
Completion and hover show source documentation in Zed and VS Code.
Try completing `import clo` to preview the clock module, or hover over
`tick` after importing it to see a usage example.
Hover over a local to inspect its inferred type. **Go to Definition** and
**Rename Symbol** work on local variables, parameters and query bindings.
Use [workspace navigation](editors/README.md#workspace-and-ecs-navigation)
to find references or rename declarations and fields across modules.
Hover over a component field for readers and writers. **Go to Implementation**
jumps to related systems and prefabs, or from a system to its schedules
and dependencies.

`build/bin/ent-lsp` is a language server for `.ent` files: it runs the
compiler's front end as a file changes and gives an editor its errors and
warnings, the outline, where a name is declared, and on hovering over a
name its declaration and comment, and for a system what it reads and
writes and what it waits for in a schedule. `editors/` has what VS Code
and Zed need to use it and to colour the source (a TextMate grammar and a
tree-sitter grammar); see [`editors/README.md`](editors/README.md).

## The dialect today

When each effect becomes visible to the rest of the program (the frame
model: queries as the unit of consistency, their end as the commit point)
is specified in [`docs/sync-points.md`](docs/sync-points.md).

- `ent.component @Position (x: f32, y: f32) capacity 100000`: scalar fields,
  abstract layout; the optional capacity bounds how many entities can have
  the component. A field may be a text, `name: !ent.text<30>`: up to 30
  bytes and their number, stored inline as one integer (the length in its
  low 16 bits, the bytes above, zero past the length), which is what the
  lowering turns the type into; `text[30]` in ent-lang, whose literals,
  joins and comparisons are integer ops on it (`docs/syntax.md`). Or a
  text of any length, `words: !ent.string` (`text` in ent-lang): the
  column holds the address of a block of its own (a length and the
  bytes), which `ent.text.own` makes of a value and `ent.text.drop` gives
  back, where a field is assigned, its component removed or its entity
  destroyed; a value is a view of such a block or of a literal's
  (`ent.text.constant`, `ent.text.of` a text of a capacity,
  `ent.text.cut` to one, `ent.text.length`, `ent.text.at`,
  `ent.text.equal`). The lowering calls the C of the
  module `text` for them (`devices/text.c`), which a module that has
  such a text imports.
- `%id = ent.spawn (@Position, @Velocity)(%x, %y, %dx, %dy) : f32, f32, f32,
  f32` creates an entity with these components, a value for every field in
  order, and returns its id. Archetypes need not be declared: the compiler
  (`--ent-infer-archetypes`, which every other pass and `ent-translate` run
  first) gives every set of spawned components an archetype, named after
  them (`@Position_Velocity`, with `_archetype` appended if the name is
  taken). A component some `ent.add` can give these entities, or some
  `ent.remove` can take away, is stored in it as optional (below), so
  entities never move between inferred archetypes; a spawn still starts
  with every component it lists. Its capacity is the smallest among the
  components that stay required, or the module's `ent.default_capacity`;
  without either it is an error. Shapes only the host spawns (through the
  generated header) are invisible to the compiler and need a declared
  archetype. `examples/bullets.mlir` spawns bullets this way.
- `ent.archetype @Body (@Position, @Velocity, @Mass) capacity 100000`: a
  table that entities are stored in, with a hard upper bound on its size.
  Declaring one takes full control: its name, capacity and storage (moves
  between archetypes, below). A spawn whose components are exactly a
  declared archetype's required ones lives there.
  The set of archetypes is closed, so every query is matched to its
  archetypes at compile time. An archetype of capacity 1 holds at most one
  entity (a player, a camera); its queries become a guard instead of a
  loop.

- `ent.archetype @Character (@Position, optional @Stunned) capacity N`: an
  optional component may be present or absent per entity. It is stored as
  its field columns plus a presence byte, so `ent.add @Stunned(%t) : f32`
  and `ent.remove @Stunned`, inside a query, write the entity's own row
  instead of moving it to another archetype. Queries that bind it run only
  for the entities that have it.
- `%id = ent.spawn @Body(%x, %dx, %m) : f32, f32, f32` spawns into a declared
  archetype, with a value for every field of its non-optional components
  (optional components start absent). Either way the new entity exists at
  once (its id is valid, lookups find it), but the query that spawned it
  does not visit it. Spawning beyond the
  capacity stops the program with a message. `ent.despawn`, inside a query,
  removes the entity it visits; the removal is deferred to the end of the
  query, so the query still visits every entity it would have. A system that
  does either and declares its access (see `ent.system`) lists in `writes`
  the components it spawns, or the declared archetype (`writes [@Body]`); to
  despawn, the components its query binds, or the declared archetype.
- `ent.add` and `ent.remove` work on any component; the archetypes decide
  what they do. Where the component is optional they set or clear its
  presence; where it is not, the entity moves to the archetype with exactly
  the resulting components (which must exist; the verifier says so
  otherwise), deferred to the end of the query like a despawn. So choosing
  between an optional component and separate archetypes is a storage
  decision: `examples/status.mlir` and `examples/status_moves.mlir` run the
  same systems both ways and print the same result.
- `%id = ent.entity`, inside a query, is the visited entity's id, of type
  `!ent.entity`. Ids stay valid while an entity moves between rows and
  archetypes and stop being alive when it is despawned. How many bits an id
  takes is up to the compiler (see Entity ids below), not the program.
- `%x, %found = ent.lookup %id @Position "x" : f32` reads a field of another
  entity, whichever archetype it lives in; `%found` is false (and the value 0)
  if the id is dead or the entity lacks the component. A component field of
  type `!ent.entity` (`@Target (entity: !ent.entity)`) is how entities refer
  to each other; `examples/homing.mlir` has missiles steering towards their
  target ship. Lookups only read. A query may not look up a field it changes
  itself (the verifier rejects it: which entities saw the old value would
  depend on iteration order), and a system with lookups is not fused with
  others for the same reason; under those rules a query with lookups still
  runs in parallel.
- `ent.apply %id @Hull "hp" add %damage : f32` writes to another entity: it
  combines a value into a field of the entity `%id`, with the rule `add`,
  `min` or `max` (signed for integers). Applies are deferred to the end of
  the query, where every target's field becomes `field ⊕ v1 ⊕ v2 ⊕ ...`
  over the values sent to it; so the query itself sees the old values and
  may read (`ent.get`, `ent.lookup`) or `ent.set` the field, and the
  applies land on top. Values are combined in a fixed order (by apply, then
  archetype, then row), so the result does not depend on how the query ran,
  in parallel or not, even for floating-point `add`. A value sent to a dead
  id or to an entity without the component is dropped. An apply sits in a
  query, not inside a loop there, and all applies of one query to a field
  use the same rule; a system that declares its access lists the component
  in `writes`.
  `examples/damage.mlir` has torpedoes damaging their target ships.
- `ent.relation @Synapse (weight: f32) capacity 1000000` declares edges
  between entities, with data: each goes from a source to a target and
  carries the fields. Edges are not entities; an entity may have any number
  of them. Inside a query, `ent.edges @Synapse out (%s: !ent.ref<@Synapse>,
  %post: !ent.entity) { ... }` visits the edges of the visited entity (`in`:
  those to it), `%post` being the other end; `ent.get`/`ent.set` read and,
  with `mut`, write the edge's fields (every edge is visited once per query,
  so the write is local). An `ent.apply` inside runs once per edge, combined
  at the query's end by apply, archetype, row and edge, so pushing values
  along edges is deterministic in parallel too. `ent.connect @Synapse %a,
  %b (%w)` adds an edge (outside queries for every query that follows, inside at the query's
  end), `ent.disconnect` inside an edge loop removes the visited one at the
  query's end. A relation may name the components its ends have
  (`ent.relation @Synapse (weight: f32) from @Neuron to @Neuron`):
  connecting checks them, and where no system despawns entities with such a
  component or removes it, lookups and applies through an edge's other end
  of that component skip the checks that the id is alive and has it.
  `examples/snn.ent` and `examples/snn_pull.ent` are a spiking
  neural network pushing spikes along outgoing synapses and gathering them
  along incoming ones; both agree with a plain C simulation to the bit.
- `ent.relation @Orbits () from @Orbit to @Body tree capacity 64` is a
  tree: an entity has at most one edge out, to its parent, and none is its
  own ancestor. Connecting an entity that has a parent gives it the new one
  (the last connect wins); an edge that closes a cycle stops the program.
  A query argument `%c: !ent.ref<@Body, up @Orbits>` is a read-only ref to
  `@Body` of the nearest ancestor that has it (the parent, else the
  parent's parent, ...), and the query visits only the entities with such
  an ancestor. `ent.query (...) cascade @Orbits { ... }` visits parents
  before their children: it runs as if it were one query per depth of the
  tree, each seeing what those before wrote, so it may read through a ref
  up the tree a field it writes itself, which is otherwise rejected like a
  lookup of one. `cascade @Orbits leaves first` visits children before
  their parents. `ent.combine %down "flow" add %v : !ent.ref<@Node, mut, up
  @Flows>, f32` combines a value into a field of the ancestor a `mut` ref
  leads to, in a query cascading along that tree; the values land when the
  depth that sent them is through. So do `ent.apply` and `ent.accumulate`
  in a cascading query, which may then not read what it sends to that way;
  `ent.despawn`, an `ent.add` or `ent.remove` that moves the entity,
  `ent.connect` and `ent.disconnect` take effect when the whole query has
  run, as in any query (the rows of entities that go or move are marked as
  they are visited and listed in order at the end), and `ent.spawn` at
  once, its entity not visited. A cascading query may be reactive, and
  then also react to the events of the ancestor a ref leads to
  (`on [changed @Local, changed @World "x" up @Under]`): an ancestor's
  stamp is read where the ancestor is, so what the query wrote there a
  depth before counts, and a change goes down the tree in one pass. An
  entity given another parent counts as well (the relation keeps the tick
  of each entity's last connect, and an event log of them). Such
  a query goes from the entities in its triggers' event logs, and from
  each one it changes, down to the children: it marks them in a bitmap
  over the tree's order (an unsorted tree's list, with the children's
  links; the rows of a tree sorted in one archetype, with each row's
  range of child rows) and visits the marked ones in that order, so its
  time follows the entities it comes to; a tree sorted in several
  archetypes has a bitmap per archetype and for every row its children's
  rows in each, and is gone through depth by depth. Over an unsorted
  tree it also goes on to the sibling after (a trigger `before`) and,
  `leaves first`, from the marked ones with the highest place in the
  list up to their parents (a trigger `down`), then to those without a
  parent, which have a mark per row. Otherwise (no log, a log that lost
  events, a child or sibling come or gone, a deep tree in several
  archetypes)
  it goes through the whole tree and runs its body where a trigger
  fired.
  It runs on one core unless its tree is sorted in one archetype (see
  Fusion and entity parallelism).
  A tree may be `sorted` (`... from @Node to @Node tree sorted capacity
  N`): the archetype that holds its entities, declared or inferred, keeps
  its rows in the tree's order, every entity after its parent, and a query
  cascading along the tree is a loop over those rows, with each entity's
  parent at a row it reads from a column, and no ids. It is a choice of
  storage with a price: the rows are put in order again whenever the
  tree's edges change or the archetype gains or loses an entity, ids are
  never rows in such a program, and no archetype is in two sorted trees.
  The tree names what its ends have; where several archetypes hold them,
  each has its rows by depth and the query goes depth by depth. `docs/syntax.md` lists what follows.
  `examples/orrery.ent` places moons from their planets and planets from
  their sun that way, and draws a body without a colour in that of the
  nearest body up the tree that has one; `examples/river.ent` sums the
  rain on everything upstream of each node, from the leaves.
- `ent.query (%b: !ent.ref<@Bar, mut>) on [changed @Hull "hp", added @Hull,
  removed @Shield] { ... }` is a reactive query, after Entitas's reactive
  systems: it runs only for the entities that had one of these events since
  it last started, and that match the query now. `added @C` fires when an
  entity gains `C` (`ent.add`, or spawned with it), `removed @C` when it
  loses `C` and stays alive, `changed @C "f"` on every write to the field
  (`ent.set`, `ent.apply`, `ent.add`, spawning), even of the same value, and
  `changed @C` on a write to any of its fields. On its first run every
  existing entity counts as added and changed. Events a query causes itself
  count on its next run; the compiler warns where it can prove that, since
  such a system usually wants to run every frame, be split, or react to a
  marker component. It also warns about triggers nothing in the program
  can fire. A query cannot react to `removed @C` and bind `C`. Writes the
  host makes through the header's column accessors are not tracked;
  spawning through the header is. `examples/reactive.mlir` redraws health
  bars only for ships that were hit. A trigger may set the capacity of its
  event log (below): `changed @Hull "hp" log 4096`, or `log 0` for none.
- `ent.resource @Clock (dt: f32, frame: i64)`: world state that exists
  exactly once and is not an entity. Systems access it with
  `ent.read @Clock "dt" : f32` and
  `ent.write @Clock "frame", %v : i64`. Reads are allowed anywhere in a
  system; writes are not allowed inside a query, where every entity would
  write the same field and so depend on the others. Inside a query,
  `ent.accumulate @Score "points" add %bonus : i64` combines values into a
  resource field instead (`add`, `min` or `max`), with the same rules and
  guarantees as `ent.apply`: combined when the query ends, in a fixed
  order, so the result is the same however the query ran.
- `ent.system @s(%params) { ... }`: what a system reads and writes is
  inferred from its body (`--ent-print-access` shows it). It may also declare
  it, `ent.system @s(%params) reads [...] writes [...] { ... }`, as a
  contract: a system that declares either list (even `reads []`) must stay
  within both, and the verifier says where it does not. `writes` implies
  read.
- `ent.query (%p: !ent.ref<@Position, mut>, ...) { ... }`: body runs once per
  matching entity; refs exist only as query arguments. Filters follow the
  arguments: `with [@Enemy] without [@Shield] any [@Fire, @Ice]` (the
  entity has every `with` component, no `without` one, and one of each `any`
  group). A query binds or filters by at least one component. Where an
  archetype always or never holds a filtered component the match is decided
  for the archetype; where it holds it optionally, by the presence per
  entity, which joins the mask of optional bindings.
- `%b = ent.has @Shield`: whether the visited entity had the component when
  the query started (the query's own adds and removes land at its end, as
  far as `has` can tell, however the component is stored); a constant where
  the archetype always or never holds it.
- `%b = ent.same %a, %c`: whether two entities are the same one (`==`,
  `!=`).
- `%none = ent.nobody`: the id of no entity (`none`).
- `"ent.table"() {sym_name, field_names, field_types, values}`: rows that
  are the program's own; `%x = ent.table.at @road "x"[%i : i32] : f32`
  reads one (nought past the last). A `prefab` and an `if` in a spawn's
  list leave nothing in the IR but the spawns they come to.
- `ent.get` / `ent.set`: field access through a ref; `set` needs `mut`.
- `"ent.each"(%inits) ({ ^bb0(%refs..., %entity, %values...): ... })`: a `for`
  over entities inside a query's body; it runs for every entity that has
  the refs' components, for the entity the query visits, reads them, and
  hands its values from one run to the next. It is lowered to a loop
  over the rows of each archetype those may be in, before the query is. What
  it sends or accumulates is combined as it goes; a ref listed in `old`
  reads a copy of its column made before the query started.
- `ent.schedule @frame(%params) { ent.run @s(...) }`: program order is the
  semantic order. `ent.run @s() if { ...; ent.yield %c : i1 }` runs the
  system only if the condition holds when the run would start;
  `ent.schedule @frame(%p: T) if { ^bb0(%p: T): ... } { ... }` runs the
  whole frame under a condition. Conditions read resources and compute
  with ops free of side effects.
- `ent.stage { ent.run ... }`: runs that commute and may execute in
  parallel; stages execute in order.
- `ent.extern @report(f32) reads [@Position] writes [@Console]`: a system
  without a body, implemented in C. A schedule runs it like any other, and
  the lowered program calls `ent_report(world, dt)` (a bool crosses as C's
  `bool`, an entity as `ent_entity`), which works on the world through the
  generated header. Its declared access is its access: every field of the
  components, resources and relations it lists, in every archetype holding
  them, and for an archetype in `writes` its set of entities (it spawns
  them, so the archetype is declared, like any shape only C spawns).
  Without `reads` or `writes` it conflicts with every other system. What
  it does outside the world (output, say) is not in the contract: extern
  systems that must keep their order because of it write a common
  resource, or declare nothing. Field writes it makes are not tracked for
  reactive queries, as for a host; edges it connects are sorted when it
  returns.
- `ent.function proc @put(!ent.text<126>)`, `ent.function @noise(f32, f32)
  -> f32`: a function implemented in C, and `ent.invoke proc @put(%line) :
  (!ent.text<126>) -> ()` its call from a system. The lowered program
  calls `ent_put(&line)`: values only (a bool as C's `bool`, a text as a
  pointer to a copy of it), at most one back, never the world. A plain
  function gives the same result for the same arguments and does nothing
  else, so its calls are computing like any arithmetic: they may run on
  several threads, or be dropped. A `proc` acts on the outside: a system
  that calls one keeps its place among all other systems, is not fused,
  and a query that calls one visits its entities in order.
  `ent.function @square(%x: f32) -> f32 { ... ent.yield %y : f32 }` is a
  plain function with a body, the program's own: its parameters are the
  body's arguments and `ent.yield` gives its value. The body only
  computes, calling other plain functions or itself, and is lowered to a
  private function `ent_square`, which gets its values as they are (a
  text as the integer that holds it) and which LLVM inlines where that
  pays. It may give several values (`-> (f32, i32)`), which are then the
  results of the function and of its calls. Its calls are `ent.invoke` like any other, so access analysis,
  staging and parallel loops treat both kinds alike.
- `ent.enum @Way ["Right", "Down", "Left", "Up"]` declares an enum, and
  `!ent.enum<@Way>` is the type of its values: a type of its own for
  fields, parameters and results, stored as the byte that numbers the
  case. As with a text and its integer, a value is computed with as that
  byte through `builtin.unrealized_conversion_cast`, which lowering
  removes. A generated C header has `ent_Way` and its cases.
- `ent.main { ent.call @setup()  ent.loop { ent.call @frame(%dt) : f32 ...
  ent.yield %done : i1 } }`: the entry point, at most one. It calls
  schedules, repeats (`ent.loop` runs its body, then stops if it yielded
  true; without a value it repeats forever), reads resources and computes
  with ops free of side effects. Lowering emits C's `main`: it allocates
  the arena, zeroes its header as `ent_world_create` does, runs the body
  and returns 0. A module without `ent.main` is a library for a C host, as
  before.

The verifier checks that every query and every resource access stays
inside its system's declared access, where it declares one, that no query
binds a component twice or writes a resource, that refs are only used by
`ent.get` and `ent.set`, and that field names and types match the
declarations.

## Access analysis and scheduling

A system's access is computed per column, `Archetype.Component.field`, from
the `ent.get` and `ent.set` ops it contains, in every archetype its queries
match; it does not need declarations, and where a system declares its
access the analysis is still finer: two systems that both write `Velocity`
do not conflict if one only touches `Body.Velocity.dy` and the other only
`Particle.Velocity.dx`, and binding a component to select archetypes is not
a read; nor is a filter, which reads at most the presence where the
component is optional. A run's condition adds its resource reads to the
run's access. Resource fields are columns too (`Clock.frame`), so a system that
writes a resource is ordered against the systems that read it, and so is
the presence of an optional component (`Character.Stunned?`): adding or
removing it is ordered against every query that binds it. Every query reads
its archetypes' entity counts (`Bullet.count`), and a spawn or despawn
writes the count and every column of the archetype, so structural changes
are ordered against every system that touches the archetype. A lookup reads
the entity table (`entities`) and the field in every archetype holding the
component; structural changes write the entity table, so a despawn waits
for the lookups before it. An apply reads the entity table too and writes
the field in every archetype holding the component, so the systems that
read that field wait for it. Reactive queries read the stamps of their
triggers (`A.C.f@`, `A.C@`, `A.C+`, `A.C-`), which the ops causing those
events write, and advance a tick counter (`ticks`) that those ops read:
a reactive system never shares a stage with a system causing observed
events. Any other op
with memory effects (a call, say) makes a system opaque, and opaque systems
conflict with everything. An extern system's access is what it declares
(`--ent-print-access` shows the columns); without a declaration it is
opaque.

`--ent-schedule` puts each run into the earliest stage after every earlier
run it conflicts with. In the example, gravity, wind and decay share the
first stage and integrate follows. Ops with effects in a schedule body act
as barriers.

## Lowering

`--ent-lower-to-loops` turns systems into private functions and schedules into
public ones with a C interface (`_mlir_ciface_<schedule>`). Each query becomes
one `scf.for` per matching archetype, and field access becomes `memref.load`
and `memref.store` on that archetype's columns. Stages dissolve into calls,
or with `parallel-stages=1` a stage of several runs becomes an `omp.parallel`
region with one `omp.section` per run. A run of an extern system becomes a
call of its C function, with the arena's pointer first; `ent.main` becomes
`main` (so no system or schedule may be called that).

## World storage

The language owns the world's storage. From the archetypes' components and
capacities and from the resources, the compiler lays out the whole world as
one arena: an i64 entity count per archetype, then each resource on its own
cache line, then one column per field at a fixed offset, each archetype's
id column, one buffer per `ent.apply` and archetype its query matches (a
target id and a value per row), each relation's edges, and the entity table
that maps an id to its archetype and row. Programs with reactive queries also keep a tick counter
and each reactive query's last tick in the header, and stamp columns after
the component columns of the archetypes that need them.
Every column starts on a 64-byte boundary, 17 cache lines past the end of
the previous one; columns packed from a page-aligned base would start at
the same cache set, which cost a single core 7-8% (see
`bench/RESULTS.md`). Lowered functions take the arena after their own
parameters and read columns through statically shaped views.

A relation is a table of source ids, target ids and a column per field,
kept sorted by source (compressed sparse rows): an offset per entity key
(its slot, or for row ids the id itself) says where its edges start, so an
`out` loop reads one contiguous range. A relation the program visits only
by incoming edges is sorted by target instead (first by source, then
stably by target, so the visiting order stays the same), and an `in` loop
reads its range in order; where the program visits edges both ways,
offsets by target and the table positions of those edges follow. Fields
of the visited entity that an edge loop sets are carried through the loop
as values and stored once after it: nothing else in the loop can reach
them, which LLVM cannot tell from the arena's views. With both, and the
relation's ends typed, the pull example takes 1.01-1.05x the time of
hand-written C (6.3-9.4x before; see `bench/RESULTS.md`).

A tree has no such table unless it is `sorted`. Every entity key has a
slot for its entity's one edge (its source's id and one, so that a new
world's zeroes are no edges; the target's id; the fields), the edges to an
entity are a list through their sources' slots, in the order they were
connected, and the ids of the entities with a parent are in a list,
parents before children, each with its parent's id next to it and its
place in a column. A connect keeps all of that as it goes: the slot is
set, the entity joins its new parent's children, and the list takes a new
leaf at its end or a new parent's id in place where the parent is before
the entity. Where the parent comes later, or the entity has children and
was not in the list, the entity goes to the list's end with everything
below it, found from child to child with the end of the list for a queue;
the entries left behind are all ones, which a walk skips, and the list
has room for twice the edges. Where that room runs out, and for a
disconnect or a host's connect, the relation is marked unclean and built
again from its slots before anything reads it: edges of and to dead entities dropped, children by key, and the
list by key, each entity after those of its ancestors that were not in
yet (most are: a look at the parent's slot, and no walk through the
tree). An entity on a cycle would wait for itself, which stops the
program. A `sorted` tree keeps
the table, sorted by source with the index by target, and is sorted again
for every change.

A despawned entity's edge and the edges to it are taken out of such a tree
with the entity (its slot cleared, its children's slots cleared and their
entries in the list set to all ones), so no edge of the tree has a dead
end. That makes the ends of a tree's edges trusted whatever the program
despawns, as long as it does not remove the component the relation names:
a cascading query over a tree whose nodes can be destroyed finds them and
their parents without checking a generation. Its ids are slots, so where
an entity is would come from the entity table; instead the tree's list has
each entity's packed location and its parent's next to their ids, noted
when the entry is made. When rows of an archetype that can hold the tree's
entities move (a despawn's swap, a move, a sort), the tree is marked
stale, and where the relation is next looked over the locations are read
from the entity table again, once. Such a tree takes 1.2-1.3x the time of
one whose nodes cannot go at 1e6 nodes when bushy, where it took 5.7x
(8.9x in two archetypes; see `bench/RESULTS.md`). A cascading
query first runs a loop per archetype for the entities without a parent,
then walks that list (`leaves first`: the list from its end, then that
loop), finding each entity by its id, without a check where the
relation's sources cannot die and can live in one archetype only. A ref
up the tree is read like a lookup of the ancestor, found by following
parents until one has the component, or, where the relation's targets are
trusted to have it, of the parent directly, which the list has at hand.
On the river (`bench/river/`) that takes 0.96-1.02x the time of C written
the same way at 1e6 nodes and 1.15-1.26x in the caches.

C that stores the nodes themselves in the tree's order takes 0.40-0.46x
the time at 1e6, and so does the program with its tree `sorted`. The
relation's sort then also moves the archetype's rows: the entities without
a parent to the front, as they are, the others behind them as listed,
through a copy of every column; the entity table follows, and a column
takes each row's parent's row. A cascading query over it is one loop over
the rows behind the roots, up or down, which reads the parent's fields at
that row: 1.01-1.04x the time of the C. A sort costs 8-24 ms at 1e6 nodes,
most of it for the edges, which are sorted either way; in a bushy tree the
order pays where the tree changes less often than every dozen steps, in a
deep one never.

A sorted tree in several archetypes cannot have every parent before its
children in one archetype's rows, since the parent may be in another. Each
archetype then has its rows by depth, an array saying where each depth
starts, and per row its parent's packed location; a cascading query is a
loop over the depths holding a loop per archetype, and reads the parent
through a branch on its archetype. With the river's nodes in two
archetypes that takes 1.2x the time of the one-archetype sorted tree when
the tree is bushy, which is 0.42x of the same tree unsorted at 1e6; a deep
tree across archetypes is better left unsorted, sorted taking 1.9x the
time (see `bench/RESULTS.md`).

An entity that is known to be alive and to have a component (the trusted
end of an edge, an id from a tree's list where nothing dies) is found
without a check: in its one archetype directly, or by a branch on its
archetype where it can be in several. Checking the row against a loaded
count behind such branches made the unsorted river in two archetypes
4-8x slower than in one; without, it takes 1.0-1.2x.

A loop that never runs in parallel visits entities in the order the
query's end combines applies in. So an apply whose field nothing else in
the query touches (no get, set or lookup of it, no second apply to it, no
add or remove of its component), and an accumulate whose resource field
nothing else in the query reads or accumulates into, are combined as the
loop visits, without buffers and the second pass (same result). Loops
that may run in parallel keep the buffers; `direct-applies=0` keeps them
everywhere. Within an entity loop that never runs in parallel, a resource
cell such an accumulate combines into is carried as a loop value and
stored once after the loop; and where both branches of an `if` store to
the same column at the same index, the value is chosen in the `if` and
stored once after it. Both keep loops vectorisable that LLVM otherwise
would not vectorise, since it cannot tell the arena's views apart. With
these, the spiking network matches hand-written C over compressed rows,
push and pull, from 1e4 to 1e6 neurons (see `bench/RESULTS.md`).
Connects append and mark the relation unclean; a sort (a stable counting
sort through scratch columns, O(edges + keys)) runs where edges changed:
at a schedule's start for edges the host connected, before a system's
next query and at its end where it connected outside queries (once,
however many connects: sorting after each made building a tree of n
entities cost n sorts), and at the end of a query that connected or
disconnected. A sorted tree's sort does not count and sort twice: it
notes each source's last edge and goes through the keys in order. And a
connect of an entity that had an edge when the tree was last sorted sets
that edge in place, at the entity's offset, instead of appending one for
the sort to prefer: giving an entity another parent then needs no room in
a table that is full. It
drops dead edges and edges to entities no longer alive. With generational
ids a slot may be reused before the next sort, so a loop only counts edges
whose own end is the visited entity. An apply inside an edge loop has, per
row, a flag saying whether the row ran the loop, and per edge a target and
a value; the end of the query walks the rows that ran and their edges in
order.

`ent-translate --ent-to-c-header` emits the C API for hosts:
`ent_world_create`/`ent_world_destroy`; per archetype a capacity, a count,
`ent_Body_spawn(world)` (returns the new id, or `ENT_NO_ENTITY` if the
archetype is full) and `ent_Body_spawn_n(world, n)`, the id column, and typed
column accessors such as `ent_Body_Position_x(world)`; entity lookups
`ent_entity_alive`, `ent_entity_archetype` and `ent_entity_row`; one accessor
per resource field such as `ent_Clock_frame(world)`; one entry point per
schedule, such as `ent_frame(world, dt)`; and a declaration of every extern
system's C function, such as `void ent_report(ent_world *world, float
arg0)`, and of every extern fn and proc, for the file that defines it.
`ent-translate --ent-to-c-extern-header` emits the declarations of the
extern fns and procs alone, with the texts they take: what the C of a
device includes. The header allocates ids exactly as
the lowered program does. Creating a world zeroes only the counts, resources
and entity counters, so capacity costs address space, not memory, until
columns are written; and, for every tree that is not sorted, the owners of
its slots (an id's width per entity key), which say whether a slot holds
an edge and must not be whatever the memory held. Parallel stages and loops assume nothing else writes the
arena while a schedule runs.

## Entity ids

The compiler picks how ids are represented from the capacities and from
which structural changes the program makes:

- **Rows**: nothing is despawned or moved and no tree is `sorted`, so an
  entity keeps its row and its id is `archetype << rowBits |
  row`. No id column, no entity table.
- **Slots**: entities move but are never despawned, so slots are never
  reused; an id is a slot of an entity table that holds only locations.
- **Generational**: entities are despawned and slots reused; an id is
  `generation << slotBits | slot`, and the table holds a generation per
  slot besides the location. Freed slots are chained through their
  locations, so the free list costs nothing extra.

Locations pack `archetype << rowBits | row` into 32 bits where they fit. An
id is 32 bits wide whenever that leaves at least 8 generation bits (so at up
to 2^24 entities); otherwise it is 64 bits. A generation wraps around at its
bit width: an id kept across that many reuses of its slot could come alive
again. The module attributes `ent.entity_id_bits = 64` and
`ent.min_generation_bits = N` trade memory for more margin. At 10^6
entities, generational ids cost 10 bytes per entity (id 4, generation 2,
location 4) instead of 24; rows ids cost nothing.

`!ent.entity` lowers to the chosen integer; the generated header's
`ent_entity` type matches it.

## Fusion and entity parallelism

Every access in a query goes through a ref to the current entity, and
different archetypes share no columns. Two consequences the lowering uses:

- `fuse-systems=1` inlines the systems of a schedule and emits one loop per
  archetype holding every matching query body in program order. This is
  legal for any sequence of systems without other effects, conflicting or
  not: running all bodies for one entity before the next gives the same
  result as running each query to completion. Fusion moves system-level
  code ahead of the queries: a system that writes a resource, or looks up
  an entity, outside its queries joins a sequence where that code comes
  before its own queries and no query before it in the sequence reads or
  accumulates into what it writes, or changes what it looks up; else it
  starts the next. A run under a condition, which runs as a whole or not
  at all, ends a sequence, and so does a system with edge loops, connects
  or a `for` over other entities in a body. A tree whose children are
  ordered by a field a fused query writes is sorted after the fused loops,
  as after the query. A system
  with lookups is fused where nothing else in the sequence changes what it
  looks up (sets the field, adds or removes the component, sends to it):
  else a lookup would find some entities changed and others not. And where
  two queries go through the same archetype, one whose body a loop does
  several entities at a time (no loop, lookup, send or call out in it) is
  fused only with its kind: fused with one that goes an entity at a time,
  its loop would too, which costs more than the pass fusion saves.
- Since no query writes a resource, a resource read inside a query is
  loaded once before the loop.
- A spawn checks the capacity, writes row `count`, allocates an id (the
  last freed slot, or the next unused one) and bumps the count. A despawn
  or move appends the row to a pending list; when the whole query has run,
  the listed rows are applied last first: a despawn frees the id (bumping
  its generation), a move appends the entity to the target archetype, and
  either way the archetype's last row moves into the hole (swap-remove),
  with the moved entity's location updated in the entity table. Within one
  query, the last structural change to an entity wins. Queries with
  structural changes stay sequential (the lists are shared), and a system
  with any ends a fused sequence.
- An apply fills the entity's row of a buffer, a target id and a value
  (or the all-ones id, "no target", where it did not run or the entity is
  masked out), so the query loop stays entity-local and may run in
  parallel. When the query has run, one sequential loop per apply and
  archetype goes over the buffer in row order, finds each target like a
  lookup, and combines the value into its field (the counts and slots that
  ids are checked against are loaded once, before the loop, since
  combining cannot change them); this happens before the
  query's despawns and moves, while every id still leads to its entity.
  Built `--parallel`, where the values are whole numbers added (or the
  least or the most kept) and combining stamps no event and orders no
  tree, that loop may run on many threads instead, each value combined
  atomically: the same in any order, and taken where it has cost less for
  each row so far (devices/sends.c, as for the groups of looped sends;
  `ENT_COMBINE` says which). On 24 threads the one loop was half of a
  step that sent from each of 262,144 entities. A
  system with applies or accumulates is fused with its neighbours where
  nothing else in the sequence touches the fields it sends to (reads,
  writes or sends to them too), and no code of a system outside its
  queries reads a resource it accumulates into: then what it sends lands
  after the fused loop as it did after its own, and an apply nothing else
  sees is still combined as the loop goes. A system after it that reads
  the field ends the sequence and starts the next, so it sees the combined
  values. (Not one that sends from a loop of a body, an inner `for` or an
  edge loop.)
- Reactive queries find their entities by version stamps: an i64 tick per
  row for each event some reactive query observes, stored only in the
  archetypes whose entities such a query can see (directly, or after
  moves). An op causing an observed event stores the current tick next to
  it; spawns stamp their row; moves carry stamps along, or stamp the move
  itself where it is the event. A reactive query starts by taking the tick
  it last started at and advancing the counter, then runs for every row and
  keeps its effects only where a stamp is newer, branch-free like a body
  masked by an optional component. Reactive systems end a fused sequence,
  since they advance the counter before their loop.
- Besides the stamps, every observed event has an event log: the entities
  whose stamp moved on to a new tick, so that a reactive query can visit
  just those instead of scanning every row (`bench/reactive/`: no single
  scheme wins at every change rate). Its capacity is an eighth of the
  entities that can carry the stamp unless a trigger asks for another
  (`log N`), and it is split into up to 64 segments, each a ring with its
  own count on a cache line of its own. An event at row r of n entities
  goes to segment r * segments / n, so the contiguous row ranges of a
  parallel loop's threads mostly append to segments of their own (an
  atomic add keeps the shared ones correct); a single shared count was
  5-40x slower than scanning with 16 threads. A reactive query notes where
  each segment ends, and on its first run, or if any segment received more
  entries since it last read it than it holds, scans as above; otherwise
  it walks the entries, running its body for each entity whose stamp still
  holds the entry's tick (its latest), that matches the query, and for
  which no earlier trigger of the query fired (so it runs once). With
  `parallel-entities`, it walks the segments in parallel once at least
  `parallel-min-events` entries are pending (default 16,384; an entity's
  latest entry is in one segment only, so no two iterations run its body).
  Writers
  stop appending to a segment once it is full for every reader, marking it
  as overflowed instead, which bounds what a frame that changes everything
  costs. Walking a log visits entities in the order events happened, so
  queries that combine applies or change which entities archetypes hold
  (both rely on row order) always scan; `explain=1` says so.
- A query that binds an optional component runs for every entity of the
  archetype and masks its stores with the presence, branch-free: every
  slot exists and belongs to the entity, so computing on an absent
  entity's stale values and keeping the old ones is safe. A body with an op
  that could be undefined on such values (division by a column, say) runs
  behind an `if` instead. `bench/churn/` measures why: the `if` form is 2-8x
  slower at medium densities.
- `parallel-entities=1` emits entity-local query loops as `scf.parallel`;
  `--convert-scf-to-openmp` turns them into OpenMP work-sharing loops, each
  alone in a parallel region. Such a loop ends with a barrier, and so does
  the region, where clang emits one for `parallel for`;
  `--ent-omp-nowait`, run after the conversion, drops the loop's (and
  `parallel-stages` emits its sections without one). With the OpenMP
  runtime's defaults the second barrier cost as much as the fork itself:
  it doubled the fixed cost of a parallel frame. A
  parallel loop only pays for its fork beyond some size, so an archetype
  whose capacity is below `parallel-min-entities` (default 1e6) always
  gets a sequential loop, and above it the count decides at run time. The
  default was the crossover on an M4 Max with the extra barrier; without
  it, parallel loops pay off from about 2e5 entities in the fused example
  and 4e5 unfused (`bench/RESULTS.md`), and the default is not lowered
  yet. With threads of the program's own (`own-threads=1`, which
  `tools/ent --threads=ent` passes with `parallel-min-entities=2048`)
  the program asks the threads above that number whether to
  (`ent_loop_many`, once for all the archetypes of a query), which they
  find by timing both ways.

- A cascading query over a sorted tree in one archetype can run a depth
  in parallel with `parallel-entities=1`: the sort notes where each depth
  starts in the rows, and for every row the rows of its children, which
  are next to each other. Where the body is local to a depth (gets and
  sets, refs up the tree, `ent.combine`, reads; nothing deferred, no
  proc), the archetype's capacity is at least `parallel-min-entities` and
  a depth holds 256 entities on average, the query goes depth by depth
  instead of row by row, and a depth of at least `parallel-min-level`
  entities (default 32,768) is an `scf.parallel`: over its rows, or, where
  the body combines into the parent, over 64 pieces of them cut at rows
  where a parent's children begin, each piece its rows in order, so every
  parent's sum is one thread's and has the order it always has. A deep
  tree, with few entities a depth, keeps its one loop. On the river at
  1e6 nodes that takes 0.47x the time of the one loop with 12 threads and
  0.37x with 4 on the fast cores (see `bench/RESULTS.md`).

## Benchmarks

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

## Milestones

- [x] **M0**: the dialect parses, prints and verifies.
- [x] **M1**: lower the toy simulation to loops and run it (from a C host
      rather than `mlir-runner`, which cannot call a schedule from an MLIR
      `main` before it is lowered).
- [x] **M2**: access analysis and a scheduling pass (compile-time parallelism).
- [ ] **M3**: layout choice (SoA/AoSoA), system fusion, benchmarks.
- [ ] Later: structural changes (spawn/despawn), change detection, relations,
      surface syntax.

## License

ent-lang is under the MIT License (`LICENSE`), except `examples/doom` and
`examples/pushover`, which are ports of GPL-2.0-or-later programs and under
that license, and `examples/beecs`, a port of beecs and under its GPL-3.0.

## Third-party code

`devices/math.ent` is derived from Sun's fdlibm (by way of FreeBSD's msun),
Arm's optimized-routines and Mojo's standard library; the Clay examples
follow Clay's; `bench/graph/check.cc` adapts a loop of the GAP Benchmark
Suite; tree-sitter's runtime headers are in `editors/tree-sitter-ent`.
Their copyright notices and licenses are in `THIRD_PARTY_NOTICES`.
