# Your first program

In about fifteen minutes you make it snow, let the mouse blow the snow around, and
turn it into a small game. You need ent-lang [installed](../README.md#install)
and an editor. No knowledge of game engines or of threads is needed.

![White snowflakes and golden ones in a black window](snow.webp)

## 1. A window with one flake

Make a project:

```sh
ent new snow
cd snow
```

Its program is in `main.ent`. Replace all of it with this:

```
import window

component Position { x: f32, y: f32 }
default_capacity 1000

world {
  Window.title = "snow"
  Window.fps = 60
  spawn { Position { x: 400.0, y: 100.0 } }
}

system draw() {
  for p: Position { circle(p.x, p.y, 3.0, 0xffffff) }
}

schedule frame() {
  begin()
  draw()
  present()
}

main {
  loop { frame() } until Window.closed
}
```

and run it:

```sh
ent run
```

A black window opens, with one white dot. Close it, or press Escape.

- `component` says what a thing can have. Here that is a position: two numbers,
  `f32`, with a fraction.
- `world` is how everything begins. `spawn` puts a thing, an **entity**, into
  the world: our flake, which has a `Position` and nothing else.
- `system draw` is a rule. Its `for` visits every entity that has a `Position`
  and draws a circle there. `0xffffff` is white.
- `schedule frame` says what happens in one picture, in this order. `begin` and
  `present` come from the module `window`: they start a picture and show it.
- `main` repeats that until the window is closed.
- `default_capacity` is how many entities there is room for.

## 2. It falls

Give flakes a speed. Below `Position`, add a second component:

```
component Speed { down: f32 }
```

In `world`, give it to the flake:

```
  spawn {
    Position { x: 400.0, y: 100.0 },
    Speed { down: 40.0 }
  }
```

Add a rule for falling, above `draw`:

```
system fall() {
  for p: mut Position, s: Speed {
    p.y += s.down * Window.dt
    if p.y > 450.0 { p.y = 0.0 }
  }
}
```

and run it in every frame, after `begin()`:

```
  begin()
  fall()
```

`ent run` again: the flake falls, and starts anew at the top.

This `for` asks for two components, so it visits only entities that have both.
`mut` says that it changes the position. `Window.dt` is how many seconds the
last picture took, so 40 means 40 points a second on any computer.

> Leave out the `mut` and see what happens. The compiler shows the line and says
> `'p' is not 'mut': bind it as 'p: mut Position' to write it`. `ent check` looks
> for mistakes like this without running the program.

## 3. Five hundred of them

One flake is no snow. Import a second module, which has numbers at random:

```
import window
import wyhash
```

Above `world`, add a function that gives a number from 0 to below a limit:

```
fn chance(n: i64, below: f32) -> f32 {
  wyrand_unit(1, n) as f32 * below
}
```

and in `world`, put a loop in place of the one `spawn`:

```
  for i in 0..500 {
    spawn {
      Position { x: chance(i * 3, 800.0), y: chance(i * 3 + 1, 450.0) },
      Speed { down: 20.0 + chance(i * 3 + 2, 60.0) }
    }
  }
```

Run it: it snows. `fall` and `draw` are as they were. They say what happens to
*every* entity with these components, whether there is one or a million.

`chance(n, ...)` gives the same number for the same `n`, so it snows the same way
each time you run it. Change the `1` in `wyrand_unit(1, n)` for other snow.

## 4. Wind from the mouse

Another rule, above `draw`:

```
system wind() {
  let push = (Mouse.x - 400.0) * 0.2
  for p: mut Position {
    p.x += push * Window.dt
    if p.x > 800.0 { p.x = 0.0 }
    if p.x < 0.0 { p.x = 800.0 }
  }
}
```

and in `frame`:

```
  fall()
  wind()
```

Move the mouse to the right and the snow drifts to the right. The further from
the middle, the stronger the wind.

You did not have to touch `fall`. That is the idea of this kind of program: what
things *have* and what *happens* to them are apart, and you add to either.

## 5. A game

Some flakes are golden, and you catch them with the mouse. Below `Speed`, add

```
tag Golden
unique Caught: i32
```

A `tag` is a component without any numbers: an entity has it or not. A `unique`
is there once in the whole world, like a score.

At the end of `world`, add twenty golden flakes:

```
  for i in 0..20 {
    spawn {
      Position { x: chance(i * 2 + 2000, 800.0), y: chance(i * 2 + 2001, 450.0) },
      Speed { down: 60.0 },
      Golden
    }
  }
```

Above `draw`, add a rule for catching them:

```
fn close(ax: f32, ay: f32, bx: f32, by: f32) -> bool {
  let dx = ax - bx
  let dy = ay - by
  dx * dx + dy * dy < 400.0
}

system catch() {
  for e, p: Position with Golden {
    if close(p.x, p.y, Mouse.x, Mouse.y) {
      e.destroy()
      Caught += 1
    }
  }
}
```

`with Golden` keeps to the golden ones. `e` is the entity itself, which is
needed to take it out of the world. Draw the two kinds differently, and the
score with them:

```
system draw() {
  for p: Position without Golden { circle(p.x, p.y, 3.0, 0xffffff) }
  for p: Position with Golden { circle(p.x, p.y, 6.0, 0xffcc33) }
  label("caught {Caught} of 20", 10.0, 10.0, 20.0, 0xffffff)
}
```

and in `frame`, after the wind:

```
  wind()
  catch()
```

Run it and catch all twenty. The golden flakes fall and drift like the others:
they have a `Position` and a `Speed`, and the rules ask for nothing else.

<details>
<summary>The whole program so far</summary>

```
import window
import wyhash

component Position { x: f32, y: f32 }
component Speed { down: f32 }
tag Golden
unique Caught: i32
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
  for i in 0..20 {
    spawn {
      Position { x: chance(i * 2 + 2000, 800.0), y: chance(i * 2 + 2001, 450.0) },
      Speed { down: 60.0 },
      Golden
    }
  }
}

system fall() {
  for p: mut Position, s: Speed {
    p.y += s.down * Window.dt
    if p.y > 450.0 { p.y = 0.0 }
  }
}

system wind() {
  let push = (Mouse.x - 400.0) * 0.2
  for p: mut Position {
    p.x += push * Window.dt
    if p.x > 800.0 { p.x = 0.0 }
    if p.x < 0.0 { p.x = 800.0 }
  }
}

fn close(ax: f32, ay: f32, bx: f32, by: f32) -> bool {
  let dx = ax - bx
  let dy = ay - by
  dx * dx + dy * dy < 400.0
}

system catch() {
  for e, p: Position with Golden {
    if close(p.x, p.y, Mouse.x, Mouse.y) {
      e.destroy()
      Caught += 1
    }
  }
}

system draw() {
  for p: Position without Golden { circle(p.x, p.y, 3.0, 0xffffff) }
  for p: Position with Golden { circle(p.x, p.y, 6.0, 0xffcc33) }
  label("caught {Caught} of 20", 10.0, 10.0, 20.0, 0xffffff)
}

schedule frame() {
  begin()
  fall()
  wind()
  catch()
  draw()
  present()
}

main {
  loop { frame() } until Window.closed
}
```

</details>

## 6. A test

Does a flake fall as fast as it should? To test a rule without a window, move it
to a file of its own. Make `snow.ent` with the two components and `fall`:

```
component Position { x: f32, y: f32 }
component Speed { down: f32 }

system fall(dt: f32) {
  for p: mut Position, s: Speed {
    p.y += s.down * dt
    if p.y > 450.0 { p.y = 0.0 }
  }
}
```

`fall` is now told how much time went by, so that a test can choose it. In
`main.ent`, delete the two components and `fall`, and import the new file:

```
import window
import wyhash
import snow
```

The time now comes in through `frame`:

```
schedule frame(dt: f32) {
  begin()
  fall(dt)
```

```
main {
  loop { frame(Window.dt) } until Window.closed
}
```

`ent run` shows the same game as before. Now write the test, in `snow_test.ent`:

```
import snow

default_capacity 10

test "a flake falls by its speed" {
  given {
    let flake = spawn { Position { x: 0.0, y: 100.0 }, Speed { down: 40.0 } }
  }
  when {
    run fall(0.5)
  }
  then {
    assert let y = Position(flake).y
    assert near(y, 120.0, 0.001)
  }
}
```

Half a second at 40 points a second is 20 points, so the flake must be at 120:

```sh
ent test
```

```
PASS  snow_test.ent  a flake falls by its speed
1 passed, 0 failed
```

Now break the rule: take the `* dt` out of `fall` and run `ent test` again.

```
FAIL  snow_test.ent  a flake falls by its speed
  snow_test.ent:14:5: assertion failed
  assert near(y, 120.0, 0.001)
  actual: 140
  expected: 120
  difference: 20
  tolerance: 0.001
0 passed, 1 failed
```

Put it back. Each test starts with an empty world of its own.

## Things to try

- Let golden flakes fall faster. Which number is it?
- Spawn a new golden flake at the top whenever one is caught.
- Give each flake a `Size` and draw it that big.
- Make it a blizzard: 10,000 flakes instead of 500. `default_capacity` must then
  be at least 10,020, as the golden ones need room too.

## Where to go next

- **[bounce](../examples/bounce.ent)**, **[snake](../examples/snake.ent)** and
  **[towers](../examples/towers.ent)** are complete programs with comments.
- **`ent doc window`** lists all you can draw and ask of the window, `ent doc` the
  other modules: sound, files, pictures and more.
- **[Your editor](../editors/README.md)** can show mistakes as you type, complete
  names and run a test with a click.
- **[The `ent` command](tools.md)** has more on tests, and a debugger.
- **[The language reference](syntax.md)** has everything else. Look things up in
  it rather than read it through.
