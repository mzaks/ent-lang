# <img src="docs/ent-lang.svg" alt="" width="48" align="top"> ent-lang

[![tests](https://github.com/mzaks/ent-lang/actions/workflows/tests.yml/badge.svg)](https://github.com/mzaks/ent-lang/actions/workflows/tests.yml)

ent-lang is a language for games and simulations: programs in which many
things move, meet and change at once. You describe the things and the rules
they follow, and the compiler turns that into fast native code, on one core or
on all of them.

**[Try the demos in your browser](https://mzaks.github.io/ent-lang/)**, all
written in ent-lang:

| [Towers](https://mzaks.github.io/ent-lang/towers/) | [Parking](https://mzaks.github.io/ent-lang/parking/) | [Junctions](https://mzaks.github.io/ent-lang/junctions/) |
|---|---|---|
| [![A tower defence game](tools/pages/shots/towers.webp)](https://mzaks.github.io/ent-lang/towers/) | [![A car that parks itself](tools/pages/shots/parking.webp)](https://mzaks.github.io/ent-lang/parking/) | [![Cars at a crossing](tools/pages/shots/junctions.webp)](https://mzaks.github.io/ent-lang/junctions/) |

## What it looks like

Snow falling in a window, the whole program:

```
import window
import wyhash

component Position { x: f32, y: f32 }
component Speed { down: f32 }
default_capacity 1000

fn chance(n: i64, below: f32) -> f32 {
  wyrand_unit(1, n) as f32 * below
}

world {
  Window.title = "snow"
  Window.fps = 60
  for i in 0..500 {
    spawn {
      Position { x: chance(i * 3, 800.0), y: chance(i * 3 + 1, 450.0) },
      Speed { down: 20.0 + chance(i * 3 + 2, 60.0) }
    }
  }
}

system fall() {
  for p: mut Position, s: Speed {
    p.y += s.down * Window.dt
    if p.y > 450.0 { p.y = 0.0 }
  }
}

system draw() {
  for p: Position { circle(p.x, p.y, 3.0, 0xffffff) }
}

schedule frame() { begin() fall() draw() present() }

main {
  loop { frame() } until Window.closed
}
```

- An **entity** is a thing, here a snowflake. **Components** are what it has: a
  position, a speed.
- A **system** is a rule. Its `for` visits every entity that has the components
  it asks for, so `fall` moves everything with a position and a speed.
- A **schedule** says in which order the systems run.

This is the Entity Component System pattern known from game engines, as a
language instead of a library. The name is *ent*-ity plus *lang*, and German
"entlang", "along": systems run along the entities.

## Why ent-lang

- **Fast by default.** The compiler decides how entities lie in memory and
  merges systems that can run together.
- **All cores, same result.** Build with `--parallel` and the loops run on many
  threads. You write no threads, and the results stay the same.
- **Tools included.** [Tests, property tests, coverage and a
  debugger](docs/tools.md), and [support for VS Code and Zed](editors/README.md).
- **Windows, sound and more** come as [modules](docs/modules.md). You can write your own
  [in C](docs/syntax.md#extern-fns-and-procs), or in languages such as
  [Rust](examples/rust) and [Mojo](examples/mojo).
- **Beyond the desktop.** Programs can also be built [for the browser](docs/sharing.md), for
  [NVIDIA GPUs](docs/gpu.md) and for [many processes](docs/ranks.md). These need
  tools that the download does not include.

## Install

For Linux (x86-64) and Macs with Apple's chips. Download `install.py` and the
archive for your system with its `.sha256` file from the
[latest release](https://github.com/mzaks/ent-lang/releases/latest) into an
empty folder. There, run

```sh
python3 install.py ent-lang-*.tar.gz
export PATH="$HOME/.local/bin:$PATH"
ent new balls --template bounce
cd balls
ent run
```

A window with bouncing balls opens; hold the left mouse button to pull them to
the mouse. The program is in `main.ent`: change something and run it again.

You also need Python 3 and a C compiler: GCC on Linux, `xcode-select --install`
on a Mac. The [quickstart](packaging/QUICKSTART.md) has the details, and
[building from source](docs/building.md) is for working on the compiler.

## Where to go next

- **Start here:** [your first program](docs/tutorial.md) turns the snow above into
  a small game, in about fifteen minutes.
- **Read some programs:** [hello](examples/hello.ent),
  [bounce](examples/bounce.ent), [snake](examples/snake.ent) and
  [towers](examples/towers.ent), from short to longer. Larger ones, such as
  [traffic](examples/traffic) and [parking](examples/parking), are in
  [examples](examples).
- **Set up your editor:** [VS Code and Zed](editors/README.md).
- **Look things up:** the [language reference](docs/syntax.md), the
  [`ent` command](docs/tools.md), and `ent doc` for the modules.
- **See how it works:** [the compiler](docs/compiler.md),
  [when changes become visible](docs/sync-points.md),
  [indexes](docs/indexes.md) and the [benchmarks](bench/README.md).
- **Read how it came to be:** the [devlog](docs/devlog/README.md).

## Status

ent-lang is a research language. It is tested on Linux and macOS, but the
language still changes from one version to the next. Versions are dates. If
something breaks or puzzles you, please
[open an issue](https://github.com/mzaks/ent-lang/issues).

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
