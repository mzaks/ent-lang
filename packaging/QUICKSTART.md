# ent-lang for Linux and macOS

On Linux, x86-64 with glibc 2.28 or newer: install Python 3.10 or newer, GCC
with its C and C++ development files, and binutils. Bounce uses X11 or
XWayland and OpenGL 3.3.

On a Mac, one with Apple's chips and macOS 13 or newer: run
`xcode-select --install` for Apple's Command Line Tools, which have the C
compiler and Python.

The compiler, LLVM tools, standard modules and a
static copy of raylib are included.

## Install and run

Keep `install.py`, the archive for your system (`*-linux-x86_64-glibc228.tar.gz`
or `*-macos-arm64.tar.gz`) and its adjacent
`.sha256` file together. In that folder run

```sh
python3 install.py ent-lang-*.tar.gz
export PATH="$HOME/.local/bin:$PATH"
ent doctor
ent new hello
cd hello
ent check
ent run
ent new ../balls --template bounce
cd ../balls
ent run
```

The installer verifies the checksum and runs a native compile and run
before activating a new SDK. It creates `ent` and `ent-lsp` links under
`~/.local/bin`. Add the export above to your shell profile if needed.
Use `--prefix DIR` to install elsewhere. Repeating the command with a
new archive switches both tools and keeps older versions under
`share/ent-lang/versions`. The checksum detects corruption. Obtain all
three files from a trusted source.

If you already extracted the archive, skip installation and use
`export PATH="$PWD/bin:$PATH"` from the extracted directory instead.

## Find a module or function

Run `ent doc` to list modules, `ent doc console` for the console example and
`ent doc console::Print` for a declaration. Search with `ent doc --search circle`.
Open the SDK's `api.html` in a browser, or generate a searchable copy in your
current directory with `ent doc --html reference.html`. It works offline.
Source links open GitHub.

## Test a function

Save this as `math_test.ent` and run `ent test` in the same directory.

```ent
fn square(n: i32) -> i32 { n * n }

test "negative numbers have positive squares" {
  assert square(-4) == 16
}
```

For native editor debugging, the Zed and VS Code extensions launch `ent dap`.
Expand entities in Locals or World to see components and individual fields.
Edit a gutter breakpoint to add a condition such as `clock.Time.frame == 3`.
To step through a program, use `ent run --debug` in a project containing
`main.ent`. Type `s` to enter systems, `n` for the next schedule checkpoint,
`world` to inspect state, `c` to resume or `q` to stop the program.

Set a breakpoint with `break FILE:LINE` and continue with `c`. You can also
start at a line with `ent run --break FILE:LINE` or `ent test --break FILE:LINE`.

Use `ent test --debug` to pause on failure or `ent test --step` to pause at each
run and assertion. Type `help` at the prompt to see the inspection commands.

Use `ent test --list` to see test names and `ent test --filter negative`
to run matching cases. Each test starts in its own process. See
`examples/testing` in the SDK for examples using prefabs, procedures, queries
and generated inputs. In `teams_test.ent`, a generator procedure creates
players and a property connects them to teams. Run only the properties
with `ent test --properties-only`. Use `ent test --coverage` to see missed
lines and conditional outcomes or `ent test --coverage-report coverage.json`
to create a JSON report. Use `ent test --watch` to rerun affected suites
while editing. In CI, `ent test --min-coverage 85 --report-junit results.xml`
checks line coverage and writes a new XML report.
Use `--cases 500 --seed 42` to choose a trial count and seed.
The runner tries to reduce a failing example automatically. Use
`--no-shrink` to run only the original inputs.

## Your first program

Hello prints five frames. In Bounce, hold the left mouse button to pull
the balls toward the pointer, Space to freeze them, and Escape to quit.
Change the 120 in the world's spawn loop to 20 and run it again.

Each project is a single `main.ent` file. Use `ent check` as you edit.
It reports compiler errors and suggestions without building an executable.
You can see several errors at once. If a broken statement obscures the rest
of the file, fix the first error and check again.
Use `ent fmt` to format `main.ent` in place. Preview the result with
`ent fmt --stdout` or run `ent fmt --check` to check formatting without
editing the file. Run `ent run` to see your changes.
Use `ent build -o demo` to keep the executable or `ent map --no-window` to
write a world map. You can also pass a filename to these commands.

Programs built with `--parallel` need nothing of the SDK where they run.
Those built with `--parallel --threads=openmp` use its OpenMP library:
rebuild them after moving the SDK. Cross-compilation, GPU support and profiling need additional tools.
