# Modules and devices

A module is a `.ent` file another one imports. Those that come with ent-lang
are found without telling it where:

```sh
ent doc                         # list them
ent doc console                 # read the module example and declarations
ent doc console::Print          # look up a component and its source location
ent doc --search circle         # search names, signatures and comments
ent doc --html reference.html   # generate a searchable offline reference
```

| For | Modules |
|---|---|
| Windows, pictures and sound | `window`, `scene`, `mesh`, `pictures`, `sound` |
| Boxes, pages and forms in a window | `layout`, `layout_window`, `markdown`, `markdown_window` |
| The terminal and time | `console`, `clock` |
| Numbers | `math` (`abs`, `sin`, `clamp` and more), `wyhash` (numbers at random) |
| Texts | `text`, `decimal`, `regex`, `pairs`, `hashes` |
| Files and data | `files`, `sqlite`, `xml`, `world` (saving and loading the whole world) |
| The network | `http`, `serve`, `websocket` |
| Other programs and secrets | `processes`, `js`, `secrets` |

They are in [devices](../devices) and [lib](../lib). Some need a library that
is not part of the download; the `.link` file
next to the module says which.

## The most used ones

### console and clock

- `console`: a program prints a line by spawning `Print { line: "..." }`;
  `write()` puts the pending lines out in order, `clear()` takes them
  away.
- `clock`: `tick()`, once a frame, sets `Time.now` (seconds since the
  first tick), `Time.dt` and `Time.frame`, and waits for the next frame if
  `FrameRate` is set.

### window

A window to draw in, with the keys and the mouse. `begin()` opens it, fills
`Window`, `Mouse` and `Keys` and clears the picture; systems then draw with
`rect`, `circle`, `sector`, `line`, `quad`, `label` and `paragraph` (colours
are `0xRRGGBB`); `present()` shows the frame and holds `Window.fps`. The
window can be given another size by the user (`Window.resizable`) and fills
the screen while `Window.fullscreen` says so; `Window.width` and
`Window.height` are what it is, every frame, in points that are as big on
every screen. `Window.zoom` draws everything so many times as big, and
`resize_window` gives the window another size.

Programs with it (`tools/ent run examples/bounce.ent`):

- `examples/bounce.ent` is the smallest;
- `examples/orrery.ent` has moons around planets around a sun, each placed
  from where the body it circles is;
- `examples/snake.ent` is snake on a board as big as fits in the window, each
  piece of the snake an entity that stays for so many more steps;
- `examples/towers.ent` is a tower defence game (bars of the layout library
  around a board that is drawn into the box between them; towers that look at
  the foes with a `for` inside their own, and send what they do to the one
  they pick; two maps, each one's road a table that a fn gives as a value):
  `tools/ent run examples/towers.ent`;
- `examples/swarm/swarm.ent` is a shoot-'em-up on a field bigger than the
  window with foes, shots and sparks in their hundreds of thousands (its B key
  fills the field to what it holds; `bench/swarm/run.py` plays it by itself
  and says how long a frame takes), all of them drawn with one call (rows of a
  buffer the window is handed), with music that follows the game: `tools/ent
  run --parallel -I examples examples/swarm/swarm.ent`;
- `examples/pacman.ent` is a whole game: the maze is a text that fns read, the
  pellets and ghosts are entities, ways, modes and the game's state are enums,
  and the only C is that of the devices and the math module.

A module's `name.link` names the libraries it needs (`-lraylib`).

### layout and layout_window

`examples/layout_demo.ent` is a window of boxes inside boxes, laid out by the
library `lib/layout.ent` (the modules in `lib/` are found without `-I`, as the
devices are), which sizes and places boxes as Clay does (fixed, fit, grow and
percent sizes with limits, padding, gaps, alignment, ratios, boxes that float,
clip and scroll, boxes that are in a box but not in its row), for the window
as big as it is, in reactive `for`s along a tree whose children are in an
order, each running only where something it reads changed. Every box needs a
`Size` and a `Stack`, also one with nothing in it: `layout` and `ui` begin with
a contract (`box_is_whole`) that stops the program where one is missing, and
of which nothing is left in a program where none can be.

`lib/layout_window.ent` measures the texts, draws (rounded corners, borders,
pictures, colours that let what is under them show, a colour laid on a box and
all that is in it), moves what scrolls with the wheel or the pointer, takes
boxes from where and what they were to where and what they are to be in so
many seconds (`Transition`: place, size, colours, corners and border, each or
not; with where a new box comes from and where one that goes away goes, which
takes no room while it does and is drawn under, among or over the others
there; how far along it is at each moment is a fn the `Transition` names, the
library's or the program's), calls a proc of the program's for a box the
program draws itself (`Custom`), lists the boxes in a panel (`Inspector`), and
offers all the steps as one schedule, `ui`: `tools/ent run
examples/layout_demo.ent`.

`examples/clay` has three of Clay's own examples written with it: its video
demo (documents picked from a list, a menu that drops down), its transitions
(boxes that are shuffled, removed, added and given other colours, each on its
way to where it now is) and its side bar with a container that scrolls
(pictures, boxes that float, a list of a hundred texts, a bar that is
dragged): `tools/ent run examples/clay/video_demo.ent`.

### markdown and markdown_window

`examples/markdown_view.ent` shows a Markdown file as a page
(`lib/markdown.ent` reads it into blocks and runs, `lib/markdown_window.ent`
sets them in lines as wide as the window: headings, lists, quotes, code,
tables, pictures, links that go to their headings, search): `tools/ent run
examples/markdown_view.ent -- README.md`.

### pairs

`lib/pairs.ent` reads lines of names and values ("host = example.org",
"Accept: text/html") as rows, some of them off ("#host = ..."), and sets, adds
or takes out one with every other byte of the text as it was (comments, blank
lines, the order): for a table of them that edits the text under it.

### sound

A program makes a sound by spawning a `Tone { pitch, to,
seconds, after, volume, wave }`, made up on the spot (a square,
triangle or sine wave or a hiss, sliding from one pitch to another), or
a `Sample { file, volume }`, a sound file; `play()`, once a frame,
starts what is pending. `Sound.volume` and `Sound.off` are for
everything. `examples/pacman.ent` has its tune and noises from it,
without a file.

### text and math

- `text`: what keeps the bytes of a `text` without a capacity, of any
  length; a module that has one imports it (`docs/syntax.md`, Text).
- `math`: `sqrt`, `sin`, `cos`, `atan2`, `floor`, `pow` and the like from
  the machine's math library, and `abs`, `clamp`, `lerp`, `length`, `pi()`
  and more written in ent-lang on top. All are fns, for `f32` by their
  plain name and for `f64` with `64` at its end.

These devices keep their state in the world, and their logic in ent-lang: their C is
`put` and `flush` for the console, `wait_until` for the clock, for the
window one small function for each call into raylib, and for sound `tone`
and `sample`.

## Modules of your own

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
that defines C functions; see [`docs/syntax.md`](syntax.md).

## Functions in C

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

## The reference that ent doc makes

Open `reference.html` in a browser. Press `/` to search or select a module
and follow a symbol link such as `#window::circle`. The SDK includes
a generated `api.html`. Links to the source open the main branch on GitHub.

The generator reads the top-level `.ent` files in [devices](../devices) and
[lib](../lib). Start declarations in column one. Put module notes and examples
in the opening `//` comment block. Leave a blank line after it, then use
`//` comments immediately above each declaration to document individual
symbols. The reference includes helper declarations as well as entry points.
