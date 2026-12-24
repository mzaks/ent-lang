# The `ent` command

Checking, running, testing, debugging, formatting and measuring programs.
With an installed SDK the command is `ent`; from a checkout it is `tools/ent`.
The examples are run from the root of the repository. The language itself is
in [syntax.md](syntax.md).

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

## Native tests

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
[the motion tests](../examples/testing/motion_test.ent). They use a function,
a prefab, a procedure and a query. The final case uses `given`, `when` and
`then` to run a system and a schedule. See [test syntax](syntax.md#tests)
for execution rules and current limitations.

## Property tests

Use `property` to run a scenario with different inputs. For example,
[the movement property](../examples/testing/reversal_test.ent) generates
a position, speed and time step, then checks that reversing the movement
returns the ball to its starting point. The [team scoring property](../examples/testing/teams_test.ent)
uses a `generator proc` to create players with different tags and
`any(entity, red, blue)` to assign them to teams.

```sh
tools/ent test --properties-only --seed 42 --cases 100 examples/testing
```

A failing assertion triggers [shrinking](syntax.md#shrinking-counterexamples).
The runner prints the reduced inputs and a replay command. Use `--no-shrink`
to inspect the original failure. See
[property tests](syntax.md#property-tests) for bounds and replay options.

## Debugging programs

Use the [native debugger in Zed or VS Code](../editors/README.md#native-debugging-in-zed-and-vs-code)
for gutter breakpoints, call stacks and Watch. Try **Ent: Motion Test**
with a breakpoint on line 8 of `examples/testing/motion.ent`. Expand
`current` → `motion.Position` → `x` in Locals or add `p.x` to Watch.
Set the [breakpoint condition](../editors/README.md#conditional-breakpoints)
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
[same inspection commands](syntax.md#debugging-programs).

To stop at the first print statement, run
`tools/ent run --break 14 examples/hello.ent` or choose **Debug Program to
Cursor** on that line in your editor. Type `locals` to inspect `late` and
`c` to stop there again on the next frame. See [source breakpoints](syntax.md#source-breakpoints)
for imported files and tests.

## Debugging tests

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
procedures such as `make_ball`. See the [debugger commands](syntax.md#debugging-tests).

## Watch mode

Run `ent test --watch` while editing. Each save reruns the affected test
files. For a live coverage view in Zed or VS Code, run
`ent test --watch --editor-coverage` from the workspace root.
See [watch mode](syntax.md#watch-mode) for scope and options.

## Line coverage

Run `tools/ent test --coverage examples/testing` to see which lines the
selected tests reach. In Zed or VS Code, choose **Coverage for Test File**
or **Coverage for Project** to highlight missed lines. See
[line coverage](syntax.md#line-coverage) for JSON reports and scope.

## Continuous integration

```sh
ent test --min-coverage 85 --min-branch-coverage 75 --report-junit results.xml
ent mutate --min-score 80
```

See [CI reporting and thresholds](syntax.md#continuous-integration) for
how coverage and mutation scores affect the exit status.

## Mutation testing

Run `tools/ent mutate --list examples/testing` to preview changes, then
`tools/ent mutate examples/testing` to see which tests detect them.
The baseline tracks which tests and property trials reach each change.
Only those cases run again. A surviving change can reveal an untested
boundary or a missing assertion.
See [mutation testing](syntax.md#mutation-testing) for options.

## Formatting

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

## Building and running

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
[`docs/syntax.md`](syntax.md).

A device is a module that touches the outside: its systems in
`name.ent`, and in `name.c` next to it the extern procs and fns they
call, which `tools/ent` compiles against the declarations generated for
them (`ent_extern.h`, which has no world in it). Instead of `name.c` it
may be `name.cpp`, an object or archive (`name.o`, `name.a`), or a command
that builds one (`name.build`), so a device can be written in any language
that defines C functions; see [`docs/syntax.md`](syntax.md). Four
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

The generator reads the top-level `.ent` files in [devices](../devices) and
[lib](../lib). Start declarations in column one. Put module notes and examples
in the opening `//` comment block. Leave a blank line after it, then use
`//` comments immediately above each declaration to document individual
symbols. The reference includes helper declarations as well as entry points.

## In an editor

For VS Code, [install the VSIX](../editors/README.md#vs-code) alongside the
SDK. Open a saved `.ent` file, press Ctrl+Space for names in scope, type `.` after a
query binding for its fields, or use **Format Document** to format the file.
Completion and hover show source documentation in Zed and VS Code.
Try completing `import clo` to preview the clock module, or hover over
`tick` after importing it to see a usage example.
Hover over a local to inspect its inferred type. **Go to Definition** and
**Rename Symbol** work on local variables, parameters and query bindings.
Use [workspace navigation](../editors/README.md#workspace-and-ecs-navigation)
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
tree-sitter grammar); see [`editors/README.md`](../editors/README.md).
