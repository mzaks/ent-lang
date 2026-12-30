# The `ent` command

One command does everything: make a project, run it, test it, debug it. This page
has what you need day to day. `ent --help` lists every option.

| Command | What it does |
|---|---|
| `ent new snow` | makes a project, the folder `snow` with a `main.ent` |
| `ent run` | builds the program and runs it |
| `ent check` | looks for mistakes without building |
| `ent build -o snow` | builds a program you can start without `ent` |
| `ent test` | runs the tests |
| `ent fmt` | tidies up the source |
| `ent doc` | shows the modules that come with ent-lang, and what is in them |
| `ent run --debug` | steps through the program |
| `ent mutate` | finds out what your tests would miss |
| `ent map` | shows in a window what the systems read and write |
| `ent doctor` | checks that everything `ent` needs is there |

`run`, `check`, `build`, `fmt` and `map` take the file to work on; without one it is
`main.ent` in the current folder. If you work in a checkout of the repository
instead of an installed SDK, write `tools/ent` for `ent`.

More: [making a program fast](performance.md), [modules and devices](modules.md),
[giving programs to others](sharing.md), [your editor](../editors/README.md) and
[the language](syntax.md).

## Running and building

```sh
ent run                         # main.ent
ent run examples/hello.ent      # another file
ent run game.ent -- level2      # words for the program, after --
ent build game.ent -o game      # a program: start it with ./game
```

Running a program again starts it at once: `ent` keeps what it built and builds
only after a change. Imported modules are found next to the file that imports
them, among those that come with ent-lang, and in folders named with `-I`.

Options for `run` and `build`:

| Option | What it does |
|---|---|
| `--parallel` | runs on all cores, with the same results |
| `--gpu` | runs `gpu system`s on an NVIDIA GPU ([more](gpu.md)) |
| `--ranks N` | runs as N processes with MPI ([more](ranks.md)) |
| `--web`, `--windows` | makes a web page or a Windows program ([more](sharing.md)) |
| `--trace` | says where the time went ([more](performance.md)) |
| `-I folder` | looks for modules there too |
| `--no-cache` | builds everything anew |

`--gpu`, `--ranks`, `--web` and `--windows` need tools that the download does not
include; the linked pages say which.

## Checking and formatting

`ent check` finds the mistakes the compiler finds, and shows several at once. Start
with the first: the others may come from it. A file without `main` is checked as a
module. It ends with status 1 if there are errors, not for warnings.

```sh
ent fmt                         # tidy up main.ent
ent fmt main.ent physics.ent    # these files
ent fmt --stdout main.ent       # show the result, change nothing
ent fmt --check *.ent           # list files that are not tidy (for CI)
ent fmt - < main.ent            # read stdin and write stdout
```

It sets indents to two spaces and evens out the spacing. Comments, texts and your
line breaks stay. A file with an unclosed bracket or text is left alone.

## Testing

Tests are in files whose names end in `_test.ent`:

```ent
fn square(n: i32) -> i32 { n * n }

test "square handles negative input" {
  assert square(-4) == 16
}
```

```sh
ent test                     # all tests in this folder and below
ent test path/to/file.ent    # one file
ent test --filter negative   # tests with this in their name
ent test --list              # only list them
ent test --watch             # again after each change, only what is affected
ent test --coverage          # show the lines and conditions no test reached
```

Each test runs in a world of its own and must assert something. To test a system,
put the world up in `given`, run the system in `when`, and look in `then`:
[the tutorial](tutorial.md#6-a-test) does it step by step, and
[the motion tests](../examples/testing/motion_test.ent) have more. All about tests
is in [the language reference](syntax.md#tests).

**Property tests** try a rule with many inputs instead of one. When one fails, `ent`
looks for the simplest input that still fails, and prints a command to run it
again. [This one](../examples/testing/reversal_test.ent) checks that a movement and
its reverse end where they began; [that one](../examples/testing/teams_test.ent) makes
up whole teams of players. ([More](syntax.md#property-tests))

```sh
ent test --properties-only --seed 42 --cases 100 examples/testing
```

**Mutation tests** test your tests: `ent mutate` changes the program in small ways, a
`<` to a `<=` say, and runs the tests for each. A change that no test notices is
something you don't test. `ent mutate --list` shows the changes without trying them.
([More](syntax.md#mutation-testing))

**In CI**, these fail when too little is covered:

```sh
ent test --min-coverage 85 --min-branch-coverage 75 --report-junit results.xml
ent mutate --min-score 80
```

([More](syntax.md#continuous-integration))

## Debugging

In VS Code and Zed you can click a breakpoint next to a line and look at entities and
variables while the program waits: see [your editor](../editors/README.md#native-debugging-in-zed-and-vs-code).
The same works in a terminal:

```sh
ent run --debug examples/hello.ent       # stop before the first schedule
ent run --break 14 examples/hello.ent    # stop at line 14
                                         # (both also where an `assert` does not hold)
ent test --debug                         # stop where a test fails
ent test --step                          # stop before and after each step of a test
```

When it has stopped, type

| | |
|---|---|
| `world` | to see everything in the world |
| `entities Position` | the entities that have a `Position` |
| `entity 0` | one entity |
| `locals` | the variables here |
| `print p` | one of them |
| `s` | to go into the next system |
| `n` | to go on to the next step |
| `c` | to run on |
| `q` | to stop the program |

`help` lists the rest, and so does the reference for
[programs](syntax.md#debugging-programs) and [tests](syntax.md#debugging-tests).

To try it on a test:

```sh
ent test --step --filter "two half steps" examples/testing/motion_test.ent
```

Type `entities Position`: the ball is at `x=2`. Type `n`, then `entity 0`: the system
has moved it to `x=5`. Type `n` twice and `entity 0` again: after the schedule it is at
`x=8`. `c` finishes the test. To watch the line that moves it, start again and type
`s` twice, then `locals`.

## Looking things up

```sh
ent doc                      # the modules
ent doc window               # one of them, with an example
ent doc window::circle       # one thing in it
ent doc --search circle      # search everywhere
```

`ent doc --html reference.html` writes it all as a page to open in a browser, and the
download has that page already, as `api.html`. [Modules and devices](modules.md)
says what there is and how to write your own.
