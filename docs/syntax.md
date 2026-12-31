# ent-lang syntax (v1)

ent-lang source lives in `.ent` files. `ent-translate --import-ent` parses
one into the `ent` dialect, with locations pointing into the source, so
errors from later passes still name the `.ent` line. Everything here maps
directly onto the dialect described in [`compiler.md`](compiler.md); the semantics of when
effects become visible are in [`sync-points.md`](sync-points.md).

```sh
build/bin/ent-translate --import-ent examples/bullets.ent -o bullets.mlir
build/bin/ent-translate --ent-to-c-header bullets.mlir -o bullets_world.h
build/bin/ent-opt bullets.mlir --ent-lower-to-loops ...   # as in compiler.md
```

`examples/*.ent` are the examples of `examples/*.mlir` written in ent-lang;
the integration tests run both and expect the same output.
`examples/filters.ent` (filters, `has`, `run_if`) and `examples/snn.ent` /
`examples/snn_pull.ent` (relations) exist only in ent-lang.

## Modules

```
import clock
import physics

system move() {
  for p: mut Position, v: Velocity {
    p.x += v.dx * clock::Time.dt
  }
}
```

A file is a module, named after the file: `import clock` loads
`clock.ent` from the directory of the importing file, or else from a
directory given to `ent-translate` with `-I dir`. Everything a module
declares is visible to the files that import it, under the name it has
there (`Position`, `tick()`); there is no access control yet.

- A file's own declaration comes before an imported one of the same name.
- A name that two imported modules declare is written with its module,
  `clock::Time`; any name may be.
- Only a file's own imports are in scope in it, not the imports of the
  modules it imports. A module is loaded once however many files import
  it; imports cannot form a cycle.
- The program is still one closed world: the compiler sees every module
  whole. In the IR and in errors a module's declaration is `clock.Time`,
  in the generated C header `ent_clock_Time_now`, `ent_clock_advance`
  (a schedule) and `ent_clock_sleep` (an extern system to define).
- A module may have a `world` (when it runs: The world, below). `main` and
  `default_capacity` belong to the program's own file.
- A module's `for` that matches no entity the program can have is left
  out without a word (a library has `for`s for what a program may not
  use); for one of the program's own the compiler says so.

A module with an implementation next to its `m.ent` is a device: that
defines its extern procs and fns (and extern systems), and `tools/ent`
builds and links it with the program. The compiler's own are in `devices/`
(`console`, `clock`, `window`, `sound`, `files`, `pictures`, `text`, `http`
(requests on libcurl, any method: devices/http.ent), `websocket`
(connections that talk both ways, RFC 6455, opened through libcurl:
devices/websocket.ent), `serve` (an HTTP/1.1
server answering requests: devices/serve.ent), `secrets` (texts kept
in the system's keyring: devices/secrets.ent), `world` (see Saving a
world below), and `math`, see Math below), found
without `-I` by `tools/ent`; each says in its `.ent` file how it is used. The
implementation is any of:

- `m.c`: C, compiled against the generated headers.
- `m.cpp`: C++, the same way; the headers are `extern "C"`.
- `m.o`, `m.a`: an object or archive built elsewhere, linked as it is.
- `m.build`: one shell command that builds such an object or archive. It
  runs in the module's directory, with `ENT_OUTPUT` (the file to write),
  `ENT_INCLUDE` (the directory of the generated headers), `ENT_CC`,
  `ENT_CXX` (the compilers `tools/ent` uses) and `ENT_CPU` (the processor
  the program is made for, as `ENT_CFLAGS` names it: `-march=native`, say,
  else nothing) set. What it needs linked
  that is known only as it builds (where its compiler keeps its own
  libraries, say) it may write to `ENT_LINK`, as `m.link` says it
  (`examples/mojo`, devices in Mojo, one of them computing on the GPU
  with answers that come in as entities some ticks later;
  `examples/rust`, a device in Rust, a crate built by cargo, its
  functions checked against their declarations by way of bindgen;
  `examples/goose`, a device in Goose, made into C and compiled with a
  shim that includes `ent_extern.h`).

Next to any of them, `m.link` names the libraries the module needs, as
arguments for the linker (`-lraylib -lm`).
Next to an `m.build`, `m.emit` is one shell command, run as `m.build` is,
that writes the module's LLVM IR (text or bitcode) to `ENT_OUTPUT`
instead, for the check of its extern fns (below; `examples/mojo`), with
`ENT_CLANG` set as well, the clang whose LLVM reads it (for a language
made into C: `examples/goose`). A Rust crate needs none.

`tools/ent` compiles the program itself with the LLVM its IR was made
with, and hands the modules' C and C++ and the link to the machine's own
compiler (`cc`, `c++`, or what `ENT_CC` and `ENT_CXX` name), which knows
where the machine's libraries are. The program is made for any machine of
its kind unless `ENT_CFLAGS` names a processor (`-march=native`); the
modules' C and C++ are made for the same one, and so are the Goose and
Rust examples' (by `ENT_CPU`). A Mojo module is made for this machine's,
Mojo's own default.

So a device may be written in any language that can define a C function:
the contract is the C calling convention, with what the headers declare.
Such a function must not let an exception or a panic leave it, must not
need a runtime the program never started, and, for an `extern fn`, must
be callable from threads its language did not create.

## Declarations

```
component Position { x: f32, y: f32 } capacity 1000
tag Enemy                                   // a component without fields
tag Close apart capacity 1000               // those with it stored apart
unique Clock { dt: f32, frame: i64 }        // exists once (a resource)
unique Score: i64                           // shorthand: one field, `value`
unique Sound { volume: f32 = 1.0, off: bool }      // what a field starts as
buffer Marks { x: f32, kind: i32 } capacity 4096   // rows the program fills
enum Way { Right, Down, Left, Up }          // a type of named cases
archetype Gun { Position, optional Stunned } capacity 4
relation Synapse { weight: f32 } capacity 100000  // edges with data
relation Follows capacity 1000                     // edges without
relation (Ship)-[Aims { w: f32 }]->(Target) capacity 64   // typed ends
relation (Orbit)-[Orbits]->(Body) tree capacity 64        // one parent each
relation (Node)-[Flows]->(Node) tree sorted capacity 64   // stored in its order
relation (Box)-[Inside]->(Box) tree ordered by Slot.at capacity 64  // children in order
default_capacity 1024
capacity Inside 4096                        // another capacity for one declared before
```

- Types: `f32`, `f64`, `bool`, `i8`, `i16`, `i32`, `i64`, `u8`, `u16`,
  `u32`, `u64`, `index`, `entity`, `text[N]` and `text` (see Text below),
  the enums the program declares (see Enums below), and the row numbers
  of its buffers, `index of Name` (see Row numbers below).
- A whole number goes where one of more bits is expected as it is (an
  `i32` where an `i64` is, as a value, an argument or one side of `+`
  or `<`: two of different sizes are computed with as the bigger). The
  other way round takes `as`. So does going between a number with a sign
  and one without (`u8` .. `u64`): see Whole numbers below.
- Every arithmetic result is one value, on every processor and the GPU.
  A fraction `as` a whole number is cut towards nought; one the type
  cannot hold is the nearest it can (its least or its most), and no
  number (NaN) is 0. A whole number divided by nought is 0 and leaves 0
  (`/`, `%`); the least number by -1 is itself and leaves 0. Whole
  numbers wrap, and a shift is by the amount's low bits.
- `none`, where an entity is expected, is no entity: the same as itself
  (`target == none`) and as no other; what is sent to it goes nowhere,
  and what is looked up of it is not found. A unique's entity field
  starts as `none` (its numbers start as 0).
- A field of a unique may say what it starts as, `volume: f32 = 1.0`
  (also `unique Score: i64 = 5`); one that does not starts as 0, `false`,
  an enum's first case or a text without bytes. The value is written out:
  a number, a bool, a case of an enum, a text for a `text[N]`, consts, and
  what computes with them. It is there from the moment the world is made,
  before any `world` runs, in a C host's world too (`ent_world_create`),
  whatever the order of the imports. What has to be computed as the
  program starts is set in `world`; a `text` of any length and an entity
  cannot have one yet. A component's fields have none: a spawn gives them.
- `capacity` on a component bounds how many entities can have it; an
  archetype the compiler infers from spawns takes the smallest capacity
  among its required components, or `default_capacity`.
- `capacity Name N` gives a component, a relation or an archetype that
  was declared before, in the file or in a module it imports, another
  capacity: a module cannot know how much the program that imports it
  needs. The last one said holds, so a program's over a module's, and a
  module's over that of one it imports.
- Archetypes need only be declared for shapes the host or an extern system
  spawns (which the compiler cannot see), or to name and size one
  explicitly.
- A component or tag that entities are given and lose (`e.add`,
  `e.remove`) is kept in place: a byte with each entity that might have
  it, cheap to set, and a `for` over those that have it walks them all
  and asks each. With `apart` (after the fields, before `capacity`) the
  entities that have it are stored apart from those that do not, in an
  archetype of their own, which the compiler makes for every kind of
  entity that is given it or loses it: to give or take it then moves the
  entity (all it has is copied), and a `for` over those that have it
  goes over just these, one after another. Worth it where few of many
  have it and a `for` over them is expensive (a `for` inside a `for`),
  not where it comes and goes all the time. Such an archetype is as big
  as the smallest `capacity` among its components allows (that of the
  tag too), or `default_capacity`; one made for a declared archetype's
  entities is named after it (`Gun_Close`), holds optionally what it
  does, and is no bigger. No archetype can hold it as `optional`.
  An entity given or losing two components kept `apart` in one run of a
  `for` is moved once, by the last of them (open: both should hold).
- A relation's edges go from a source entity to a target entity and carry
  its fields. They are not entities; `capacity` bounds how many there are.
  An entity may have any number of edges, also several to the same target.
  `(C)-[Name]->(D)` names the components the sources and targets have
  (either may be left open, `()`); connecting checks them. Where no system despawns entities with `C` or
  removes it (and likewise for `D`), reading `C` of an edge's other end
  (`if let x = C(other).f`) is compiled without checking the id, though it
  is still written with `if let`.
- A relation declared a `tree` gives every entity at most one edge out, to
  its parent, and lets none be its own ancestor. Connecting an entity that
  has a parent gives it the new one instead (the last `connect` wins); an
  edge that closes a cycle stops the program. A `for` can read up a tree
  and follow it in order (arrows in its head, `top down` and `bottom up`,
  below).

## Systems and queries

```
system move(dt: f32) {
  for p: mut Position, v: Velocity {
    p.x += v.dx * dt
  }
}
```

A system takes parameters and runs statements; its access is inferred. It
may declare a contract the compiler checks: `system move(dt: f32) reads
Velocity writes Position { ... }`.

`for` (at the top level of a system, or in a counted `for`, a `loop` or
an `if` there) visits
every entity with the bound components:

```
for e, p: Position, h: mut Hull with Enemy where h.hp < 10 on changed Hull.hp {
  ...
}
for e, h: mut Hull with Enemy, any(Fire, Ice) without Shield { ... }
for e with Enemy { ... }          // binds no component
for with Enemy { Count += 1 }     // nor the entity
```

- `e,` (optional, first) names the visited entity: `e` is its id, and
  `e.destroy()`, `e.add(Shield)`, `e.add(Stunned { seconds: 2.0 })`,
  `e.remove(Shield)` change it (deferred as the sync-point rules say).
  `e.has(Shield)` is a bool: whether the entity had `Shield` when the `for`
  started, so `if e.has(S) { e.remove(S) } else { e.add(S) }` toggles it
  however `S` is stored.
- `name: Component` binds a component read-only, `name: mut Component`
  writably.
- `optional name: Component` (after the first binding, or in the first
  node: `(e, b: Box, optional t: Label)`) binds a component the entities
  may be without: the `for` visits those without it too, and its fields
  are read with `if let v = name.field { ... } else { ... }`. Only read;
  to change it, visit the entities that have it in a `for` of their own.
- `with A, B` only filters: the entities must have them. `any(A, B)` in
  the `with` list: they must have at least one of them.
- `without A, B`: the entities must have none of them.
- Filters read only whether an entity has a component, never its fields, so
  a system filtering by `C` does not wait for one writing `C`'s fields. Where
  an archetype always or never holds the component, the compiler decides for
  the whole archetype; where it holds it optionally, per entity.
- With arrows, the head is patterns, and binds components of other
  entities too. A node is an entity in parentheses with what is bound of
  it; the first node is the entity the `for` visits.

  ```
  for (b: mut Box, s: Size)-[Inside]->(outer: Box, k: Stack) { ... }
  ```

  `-[Relation]->` leads to the entity's parent along a tree: `outer` and
  `k` are the parent's `Box` and `Stack`, and the `for` visits only the
  entities whose parent has both. The entity itself need not have what
  is bound of the parent, and may be filtered not to. With `mut`
  (`(n: Node)-[Flows]->(down: mut Node)`) a field can be combined into
  (`+=`, `-=`, `min=`, `max=`), in a `for` that goes along the tree (`top down`, `bottom up`).
- `-[Relation*]->` leads to the nearest ancestor that has what is bound:
  the parent, or else the parent's parent, and so on
  (`(b: Body)-[Orbits*]->(t: Tint)`).
- Further patterns follow after commas, each from or to the visited
  entity, which is named by its own name or one of its bindings:
  `(prev: Box)~[Inside]~>(b)` binds the sibling before, the child of the
  same parent that comes right before the entity in a tree whose children
  are in an order (`tree ordered by`), if it has the component. It is
  read, never written.
- Arrows go on up from the visited entity, each a step from the node
  before it: `(b: Box)-[Inside]->(outer: Box)-[Inside]->(far: Box)` binds
  the parent's and the parent's parent's, and a node on the way may be
  left empty, `()`, where nothing of it is read. A step may be `*`, to
  the nearest ancestor of the node before it that has all its node binds
  (`(t: Thing)-[Inside]->(floor: Thing)-[Inside*]->(c: Tint)`: the
  nearest above the floor with a `Tint`), and may be along another tree
  (`(room)-[Inside]->(home)-[Feeds]->(p: Power)`). What several arrows,
  or a `*` to a node that binds several components, lead to is read,
  not written.
- An arrow that goes on can also lead to a sibling of the node before
  it, along a tree whose children are in an order:
  `(b)-[Inside]->(outer)~[Inside]~>(aunt: Box)` binds what the box after
  the one `b` is in has, `(b)-[Inside]->()<~[Inside]~(uncle: Box)` the
  one before it. Read, not written; and since a sibling on the way may
  be one the `for` has yet to visit, it does not read from it a field it
  writes.
- The other way along the siblings, `(b)~[Inside]~>(next: Box)` binds the
  sibling after. It is yet to be visited: a `for` does not read from it a
  field it writes.
- A node at the other end can name its entity, alone or before what it
  binds: `(b: Box)-[Inside]->(parent)`, `(parent, outer: Box)`. The name
  is the entity's id, to send a value to (`Box(parent).w += 1.0`) or to
  connect; by itself it takes the relation to say what that end has.
- Two entities are compared with `==` and `!=`, whatever names them: the
  one a `for` visits, one at the other end of an arrow, one a field or a
  unique holds (`if into != ez.up { ... }`).
- `optional` before a pattern: the `for` also visits the entities without
  that parent, ancestor or sibling, and what the pattern binds is read
  with `if let v = name.field { ... } else { ... }`. See Trees below.
- After the first pattern, an arrow can be written either way round,
  `(outer: Box)<-[Inside]-(b)` and `(b)<~[Inside]~(prev: Box)`: it is the
  arrow's direction that says which end is which. An arrow to the visited
  entity (from its children) is not for the head: see the loop below.
- `top down Relation`, after the filters, visits parents before their
  children along the tree: first the entities without a parent, then
  those below them, each seeing what the `for` wrote before it. `bottom
  up Relation` visits children before their parents. Which of two
  entities that are not above one another comes first is then the tree's
  business. With `bfs` or `dfs` before the relation it is said:

  | clause | order |
  |---|---|
  | `top down bfs R` | depth by depth, the children of one entity next to each other |
  | `bottom up bfs R` | the same from its end |
  | `top down dfs R` | an entity, then all that is below it, then the next |
  | `bottom up dfs R` | all that is below an entity, then the entity |

  See Trees below.
- `by name.field`, in that place, visits the entities in the order of a
  number they have, and `in turn by name.field` has each of them
  see what those before it did. See "In order, and in turn" below.
- `where cond` runs the body only where `cond` holds.
- `on changed C.f, changed C, added C, removed C` makes the query reactive.
  A component can be named by its binding (`changed b.w`), and another
  entity's event is asked that way (`changed outer.x`, in a `for` that
  goes along a tree: see Trees below);
  `log N` after a trigger sets its event log's capacity (`log 0`: none;
  by default an eighth of the rows of the largest archetype it watches,
  and no more than 2^20).
  Such a `for` goes through the log of what happened, not through every
  entity, so it costs by how much changed. It goes through all of them,
  running its body only where a trigger fired, on its first run and
  where a log has lost events. (A log that is full loses what comes for
  each of its readers, once; after that it no longer waits for one that
  runs seldom or never, which goes through all when it does run.) Where what it does must land in the
  order of the rows (it spawns, destroys or moves entities, connects,
  gives rows to a buffer, keeps a running sum, or sends whole numbers
  to a field it also reads), it takes the rows the log names, puts them
  in order and runs its body for them so, on one thread: what it does
  comes out as a scan's would (whole numbers sent to a field it reads
  wait for its end, as they do in a scan; so do whole numbers sent from
  a loop of its body, and the edges one place connects there land in
  the order of the rows and then of the loop's turns). It still goes
  through all of them where it sends fractions to a field it also
  reads, sends with `=`, gives rows to one buffer or edges to one
  relation from two places, gives rows from a loop of its body, or
  reacts to an ancestor's events (`via`). Whole numbers sent with `+=`, `-=`, `min=` or `max=`, and
  how many entities it ran for, come to the same in any order: those
  are combined as it goes, on one thread.

Inside a `for`, another `for` over entities runs its body for every
entity of a kind, for the entity the outer one visits:

```
for me, t: Tower, a: mut Aim {
  var best = t.range * t.range
  var target = me
  var found = false
  for e, en: Enemy without Hidden
      where (en.x - t.x) * (en.x - t.x) + (en.y - t.y) * (en.y - t.y) < best {
    best = (en.x - t.x) * (en.x - t.x) + (en.y - t.y) * (en.y - t.y)
    target = e
    found = true
  }
  a.found = found
  if found { Life(target).hp -= t.damage }
}
```

- It has a name for the entity (optional, first), bindings, `with`,
  `without` and `where`; no `mut`, `optional`, `on`, arrows or order. It
  visits its entities in a fixed order, all of them for every entity of
  the outer `for`: as many runs as the two numbers multiplied.
- It reads its entities. What the outer body finds it keeps in its own
  vars, which the inner body may assign: they go round with the loop.
  The inner entity's name is a value (`target = e`), to send to
  (`Life(target).hp -= damage`) or to keep in a field. A var that is to
  say which entity starts as `none`.
- The outer entity's own fields are read and written in it as outside.
- What it sends to another entity (`Health(foe).hp -= harm`, to every
  foe near a blast) and what it accumulates into a unique (`Hits += 1`)
  lands as it goes, once for each of its entities; so nothing else in
  the outer `for` reads or sets that field, or reads that unique.
- Connecting, spawning, destroying, `add` and `remove` are for after the
  loop, not in it.
- It may bind a component the outer `for` binds `mut`, and read the
  fields that one does not set. A field the outer one sets it reads only
  as it was before the outer `for` started, with `old`:

  ```
  for me, s: mut Spot {
    var sum = 0.0
    var n = 0.0
    for o, other: old Spot where o != me {
      sum += other.x
      n += 1.0
    }
    if n > 0.0 { s.x += (sum / n - s.x) * 0.1 }
  }
  ```

  Without `old` that is an error, since of the others some would be set
  already and some not. With it a copy of the column is kept for as long
  as the outer `for` runs, and the inner one reads the copy: every entity
  sees the others as they were, at the price of the copy. (Or the new
  value goes into another field, and a second `for` copies it over.)
- One deep: no `for` over entities inside it, and none inside a `for`
  over edges. A `for` with one in it that only reads runs in parallel
  like any other (from fewer entities: its work is the two numbers
  multiplied); one whose inner `for` sends or accumulates runs on one
  thread, in order.

Inside a `for`, another `for` with an arrow visits the entity's edges.
One end is the visited entity, by its name or one of its bindings; the
arrow says whether the edges go out of it or come into it:

```
for e with Spiked {
  for (e)-[s: Synapse]->(post) {          // edges from e; post: the target
    Neuron(post).input += s.weight
  }
}
for n: mut Neuron {
  for (pre)-[mut s: Synapse]->(n) {       // edges to n; pre: the source
    s.weight *= 0.99                      // `mut`: the edge's fields
    if s.weight < 0.001 { s.disconnect() }
  }
}
for c: mut Content {
  for (inner: Box)-[Inside]->(c) {        // the boxes inside this one
    c.width += inner.w
  }
}
```

In the brackets: the relation, before it a name for the edge where its
fields are read (`s: Synapse`), and `mut` where they are written. The
other end is `(name)` for its id, `()` for nothing, or binds components of
it (`(inner: Box)`, `(pre, n: Neuron)`): the body then runs for the edges
whose other end has them, and a field is read like any other
(`inner.w`). With `mut` (`(inner: mut Box)`) a value can be sent to a
field, `inner.w += 1.0`, which lands when the outer `for` ends, like
`Box(id).w += 1.0`.

Edges are visited in a fixed order: by source, then in the order they were
connected (a tree's edges into an entity: in the order they were
connected); in another with `by s.field`, and only some with `where`
(see Indexes of a relation). `s.disconnect()` removes the edge when the outer `for` ends.
Edge loops do not nest, and a `for` may not visit a relation both ways if
either loop writes the edges. A `+=` into another entity's field inside an
edge loop runs once per edge.

### In order, and in turn

```
for t: Thing by t.born { Seen += { born: t.born } }

for e, m: mut Mobj in turn by m.id {
  let roll = Random.index            // as the one before left it
  Random.index = (roll + 1) & 0xff
  if let health = Mobj(m.target).health {
    if health > 0 {
      Mobj(m.target).health -= roll  // there before the next one looks
    }
  }
  if m.health <= 0 { e.destroy() }
}
```

A `for` visits its entities in an order that is the storage's, and its
bodies do not see one another: that is what lets them run on all cores.
Where the order is the program's business (who moves first, who gets the
last one, whose draw from a stream of numbers comes when), it is said
after the filters, where `top down` stands for a tree:

- `by name.field` visits the entities one after another by a field they
  all have, the smallest value first: a whole number, a fraction (`f32`,
  `f64`), an enum (by its cases' order) or a bool (false first), of a
  component the `for` binds (`t.born`) or names after `with`
  (`Thing.born`). Entities with the same value (`==`: nought below nought
  as nought) come in the storage's order. A NaN has no place of its own.
- After it, a slice of that order: `from a` and `to b` (the entities
  whose value is `a` or more and below `b`), and of those `first k` or
  `last k` (the k smallest or largest, an i32; none for 0 or below),
  visited smallest first still: `for c: mut Car by c.key from lo to hi
  first 10 { }`. The values are worked out before the `for` starts; the
  slice is of the entities the `for` goes over by their components (with,
  without), and its `where` asks of those. Not with `in turn`.
- Where a sorted index by the same field holds the same entities (`index
  Name of Car by key`, see Indexes) and the program reads it too, the
  `for` takes its order from it rather than sorting them: the same
  entities in the same order, without the sort, and its slice found by
  halving the rows. Not where nothing else reads the index (made for the
  `for` alone it would cost more than the sort), where the system changes
  the field or which entities there are elsewhere than in the `for`
  itself (the index is made when the system starts), nor on the GPU. The values are those
  the field had when the `for` started.
- It is one `for` still, with one end. What shows of the order is what
  shows of any order: a buffer's rows lie in it, a proc is called in it,
  and what is sent to other entities and added into uniques is combined
  in it. Those land as the `for` goes, so it does not read or set a field
  it sends to, read a unique it adds into, or read a buffer it gives rows
  to (as a `for` along a tree does not). Who is destroyed, or moved by
  `add` and `remove`, is so when the `for` ends, and what is spawned is
  not visited. A `for` by a field (or `in turn by`) may react to its own
  entity's events too (`for a: mut Ask in turn by a.serial on added At`,
  the `on` after the `by` and its `where`): the entities the log names,
  or on a first run and where the log lost events those whose stamps say
  so, put in the field's order, the rest as without `on` (not to the
  events of another entity along a tree, nor on many processes; the
  crawler's turns at its hosts, examples/http/crawl.ent,
  `test/Integration/reactive_by.test`).
- `in turn by name.field` makes each entity a `for` of its own, one
  after another in that order. Whatever the body does is done when the
  next entity's turn comes, and whatever it reads is as it is then:
  - another entity's field, by its id (`Mobj(id).health`) or in a `for`
    inside (no `old` to say: there is no before), also one this `for`
    sets;
  - a field of another entity is set like one of its own, with any
    assignment (`Mobj(id).flags |= HIT`, `Mobj(id).target = e`), and is
    there at once;
  - a unique is read and assigned like outside a `for` (`Random.index =
    ...`, `|=` and the rest), and so is a buffer: a row more (also in a
    `for` inside, once for each of its entities), a row changed
    (`Near[i].gone = true`), emptied, its length read as it is; and a
    proc may be given a buffer `mut`.
  - `e.destroy()`, `e.add(C)` and `e.remove(C)` take effect when the
    entity's own turn ends, and so does a `connect`: those after it find
    it gone, or with the component, and the tree as it is then.
    `e.has(C)` is as it was when the turn started.
  - An entity that is spawned in a turn has its own turn in the same
    `for`, where its number says, if that is not below the number of the
    entity that spawned it. (With a counter for a number, what is
    spawned comes last, in the order it was spawned in.)
- Such a `for` runs on one core, and a system with one is not run
  together with its neighbours. It costs putting the entities in order
  each time it runs: one look over them where the storage's order is
  the one asked for (a counter given at spawning, with nothing
  destroyed), else a sort by the bytes of the numbers (a pass for each
  byte in which they differ, eight at most); and, for each entity,
  finding it by its id. With 20,000 entities and a body of one addition,
  a `for` by a counter takes 0.025 ms where the plain one takes 0.0014,
  0.24 ms where the storage's order is the one asked for backwards, and
  0.18 ms by numbers at random (this machine, built for it). So an order
  at random is a number at random for each entity to go by. Built with
  `--parallel`, from 16,384 entities on, the keys are listed and sorted
  on many threads, by the same passes and so in the same order; and
  where the body does nothing but give rows to buffers (each `+=` in the
  body itself, under no `if` or loop) and read, the entities are visited
  on many threads too, each writing its rows where they go in the order.
  A million by numbers at random so: 5.9 ms where 11.1 on one core.
- `in Name` in place of `by`: the entities the rows of buffer `Name`
  name, by its field of entities (`in Name.field` where it has more than
  one), in the order of the rows, once for each row (an entity named
  twice is visited twice). Those the `for` does not match, by what it
  binds and its `with`, `without` and `where`, it passes over; so does a
  row whose entity is gone. Otherwise as `by`: one `for` with one end, or
  with `in Name in turn` a `for` for each row. The rows are taken when
  the `for` starts, so it may give the buffer rows or empty it. So a
  queue, of the entities a step must look at where the others have
  nothing to do: a breadth-first search goes from the pages it reached
  last only:

  ```
  for e, n: Node in Frontier in turn {
    for (e)-[Link]->(v: mut Depth) {
      if v.d < 0 {
        v.d = level
        Reached += { who: v }
      }
    }
  }
  ```

  It costs copying the rows' entities and finding each by its id, no
  sort. Not on the GPU, nor with `by` or along a tree. (Where the order
  does not matter, a set is that queue on all cores: see Sets.)
- A `var` from outside is still not assigned in it: a unique does that.
  It does not react (`on`) or go along a tree, and binds what its own
  entities have, no arrows.

### Trees

```
relation (Orbit)-[Orbits]->(Body) tree capacity 64

system place() {
  for (b: mut Body, o: Orbit)-[Orbits]->(center: Body) top down Orbits {
    b.x = center.x + cos(o.angle) * o.distance
    b.y = center.y + sin(o.angle) * o.distance
  }
}

system draw() {
  for b: Body, t: Tint { circle(b.x, b.y, b.radius, t.color) }
  for (b: Body)-[Orbits*]->(t: Tint) without Tint {
    circle(b.x, b.y, b.radius, t.color)
  }
}
```

`examples/orrery.ent` is this program: moons around planets around a sun.

A `for` sees other entities as they were when it started, which is why it
may not read a field of another entity that it writes itself: some would
have been visited before and some not. `place` does just that, and
`top down` is what makes it mean something: the `for` runs as if it were
one `for` per depth of the tree, each seeing what those before it wrote.
So `center.x` is where the body's parent is this frame, however deep the
tree, and in whichever order the bodies were spawned. Without `top down
Orbits` the compiler rejects `place`. `draw` reads `Tint`, which it does
not write, and needs no order.

- With an arrow up the tree it goes along, a `for` visits no entity
  without a parent, since that has no ancestor. Without one it visits
  those first.
- Which of two entities that are not above one another comes first is
  the order they were connected in: a tree takes most changes in where
  they happen, a new leaf at the end of its order, a node that gets
  another parent where it is. So two programs that build the same tree in
  another order may add a parent's inflows in another order, and their
  sums of floats differ in the last bits. A node put under one that
  comes after it, or given a parent when it has children, goes to the end
  with everything below it. (A disconnect has the order made again, by
  the entities' ids with every entity's ancestors before it; so do edges
  a host connected, and an order that has run out of room for nodes that
  moved.) A `sorted` tree's order is its shape's alone.
- Destroying an entity takes its edge and the edges to it out of the
  tree when the `for` that destroyed it ends: its children have no parent
  from then on, with all that is below them as it was. (Other relations
  keep the edges of a destroyed entity until they are next sorted.)
- Where the relation says what its targets have (`to Body`) and nothing
  destroys bodies or takes `Body` away, `-[Orbits*]->(c: Body)` is the
  parent's too,
  read without a search or a check.

The other way, from the leaves:

```
relation (Node)-[Flows]->(Node) tree capacity 100000

system run() {
  for n: mut Node { n.flow = n.rain }
  for (n: Node)-[Flows]->(down: mut Node) bottom up Flows {
    down.flow += n.flow
  }
}
```

`examples/river.ent` is this: every node's flow becomes the rain on all
that is upstream of it. `bottom up` runs the depths from the deepest to
the entities without a parent, so a node has what all above it sent when
it passes its own on. What goes into an ancestor through a `mut` binding
lands when the depth that sent it is through, combined in the order the
`for` visits the entities, which is fixed; so the `for` may read the field
of its own entity, but not through an arrow up the tree or with `if
let`, where it would see what others of its depth sent. An ancestor's
field is only combined into, never assigned.

**Children in an order.** A tree may give the children of an entity an
order, by an integer field of theirs:

```
component Slot { at: i32 }
relation (Box)-[Inside]->(Box) tree ordered by Slot.at capacity 256

for (b: mut Box)-[Inside]->(outer: Box), optional (prev: Box)~[Inside]~>(b)
    top down Inside {
  b.x = outer.x
  if let x = prev.x, let w = prev.w { b.x = x + w }
}
```

`lib/layout.ent` places boxes this way: each where the one before
it in the same box ends, the first where the box they are in starts.

- The children of an entity are ordered by the field, smallest first. A
  child without the component counts as 0, and children with the same
  value are in the order they were connected: a tree nobody gives slots
  is in connect order.
- A `for` that goes along the tree `top down` visits the children of an
  entity in that order (not `bottom up`), and so does an
  edge loop over the edges into an entity. So such a `for` may read
  from the sibling before what it writes, as it may from the parent: the
  sibling
  before has been visited.
- `~[R]~>` is from the sibling right before, and only that: if it does not
  have the component, the binding is not there (the `for` does not visit
  the entity, or with `optional` finds nothing), and no earlier sibling
  is taken instead.
- With every pattern along the tree `optional`, a cascading
  `for` visits the entities without a parent too, first, as one without
  such bindings does.
- Reordering is a write to the field, in any `for`. The tree puts its
  children in order again before the next `for` after a write to the
  field and after a `connect`: all of the tree, some milliseconds for a
  million nodes, so this is for trees that are reordered now and then.
  A host that writes the field through the header is not noticed until
  something is connected.
- Together with `sorted` (`tree sorted ordered by Slot.at`), the rows
  are in the tree's order with the children of an entity in theirs: the
  sibling before is the row before. Across several archetypes such a
  tree is read by its list.
- Not yet: an order by a float.

**An order asked for exactly.** `top down` and `bottom up` alone promise
only that parents come before their children, or after: which of two
nodes that are not above one another comes first is as the tree is
stored, and costs nothing. Where it shows (a `for` that draws, sends,
prints or adds up floats), `bfs` or `dfs` says it:

```
for b: Box, t: Tint top down dfs Inside {
  rect(b.x, b.y, b.w, b.h, t.color)      // a box, then all that is in it
}
```

- `bfs` is depth by depth, the entities without a parent first (last,
  `bottom up`); in a depth the children of one entity are next to each
  other, in the order the tree has them. `dfs` is an entity and then all
  that is below it (`bottom up`: all that is below it and then the
  entity), child by child in the tree's order. Both give the same order
  whether the tree is `sorted`, `ordered`, both or neither.
- The rules about reading what the `for` writes are those of the
  direction: `top down` may read the parent and the sibling before,
  `bottom up` the children.
- A tree that is `sorted` or `ordered` is stored breadth first, so `bfs`
  costs it nothing. Every other exact order is worked out from the tree
  and kept until the tree changes (a connect, a destroyed node, another
  order of siblings); the entities are then found one by one. At a
  million nodes a `for` in such an order takes 1.2 ms where the one
  without takes 0.6, and 10-17 ms in a step that changed the tree
  (`bench/RESULTS.md`). One order is kept per tree: two `for`s that ask
  for different ones work theirs out in turn. Such a `for` runs on one
  core and, if reactive, goes through the whole tree.

**Sorted trees.** A tree may ask for its entities to be stored in its
order:

```
relation (Node)-[Flows]->(Node) tree sorted capacity 100000
```

The archetypes that hold them, declared or not, then have their rows in
the tree's order (the entities without a parent first, then the others by
their depth), and a `for` that goes along the tree reads them one
after another and finds each parent where it is, instead of walking a
list of ids: the river's sum takes 0.4x the time at a million nodes in a bushy
tree (`bench/RESULTS.md`). Nothing else about the program changes; it is a
choice of storage, and it has its price:

- Every change puts the rows in order again, all of them with all their
  fields: a `connect` or disconnect of the tree, and a `spawn` or
  `destroy` in the archetype (outside a `for`, before the next `for` or
  when the system ends; in a `for`, when it ends). At a million nodes in
  a bushy tree that is some 24 ms, 18 of them for the edges, which are
  sorted with or without it: dozens of passes over the tree. In deep,
  narrow trees the order gains nothing.
- Rows are not the order of spawning any more, and move. What is combined
  in the order of rows (`+=` into another entity or a unique in a plain
  `for`) is combined in an order that depends on the tree, which shows in
  the last bits of floats; a C host cannot keep a row across a call.
- No entity's id is its row in such a program: reading another entity
  (`if let`, `+=`) goes through a table, everywhere.
- Which archetypes are sorted follows from what the relation says its
  ends have (which it must, and which nothing may remove):
  every archetype with either. A tree in one archetype is one pass over
  its rows. A tree in several (the orrery's bodies come in three shapes)
  is read depth by depth, in each the rows every archetype has of it: in a
  bushy tree that costs a fifth more than in one archetype and is still
  less than half of unsorted. A deep, narrow one (fewer than 64 nodes a
  depth) is read by the tree's list instead, every node with where its
  row and its parent's are, which costs up to 1.7x of one archetype.
  Across archetypes, what
  children send to a parent is combined by archetype and then by row, not
  in the order unsorted has, so sums of floats differ in their last bits
  between the two.
- An archetype's rows have one order: two sorted trees with their
  entities in the same archetype are an error. Any number of other
  relations, and of trees that are not sorted, are no trouble, since edges
  hold ids and not rows.

A cascading `for` may also do what any `for` does to the world beyond its
own entity:

```
for (e, n: Node)-[Under]->(parent: Node) top down Under
    where parent.total > 100 {
  Pruned += 1                // into a unique
  Stats(Keeper).lost += n.local   // into an entity it has the id of
  e.destroy()
}
```

- `+=`, `-=`, `min=`, `max=` into a unique, and into a field of another
  entity (`Component(id).field += v`), land when the depth that sent them
  is through, in the order the `for` visits the entities. So the `for` may
  not read a unique it adds into, nor read or set a field it sends to
  that way, of any entity: an entity of the same depth would see what
  those before it sent.
  A `for` that goes depth first (`top down dfs R`, `bottom up dfs R`)
  has one order, an entity and all below it before the next, and may
  read a unique it adds into: each entity sees what those before it
  added (`let line = Next` and `Next += 1` number them as they come).
  That is the order where it reacts too, among those it runs for.
- `e.destroy()` takes effect when the whole `for` has run, as in any
  `for`: every entity is visited as the tree was when it started, a
  destroyed node's children too, with their parent still there to read.
- So does everything else that changes which entities there are, what
  they have, or the tree: `e.add(C)` and `e.remove(C)` where they move
  the entity to another archetype, `connect` (also of a node the `for`
  has just spawned, to the node it visits) and `s.disconnect()` in an
  edge loop. `spawn` makes its entity at once, and the `for` does not
  visit it. A tree can be grown, pruned and rearranged from a `for` that
  walks it, and is walked as it was.

A cascading `for` may be reactive, and then react to what happened to
the ancestor it binds as well:

```
system place() {
  for (w: mut World, l: Local)-[Under]->(above: World)
      top down Under
      on changed l, changed above.x {
    w.x = above.x + l.x
  }
}
```

`changed above.x` is the event of the entity `above` is taken
from: the body runs for a node whose own `Local` changed since the `for`
last ran, or whose ancestor's `World.x` did, which includes what this
`for` wrote when it visited the ancestor a moment before. So moving one
node places it and everything below it again in the same pass, and no
other node's body runs. What the `for` wrote into ancestors it has
thereby passed down: the next time it runs that is no event.

- Only `changed` can be asked of another entity; the `for` must go along
  the tree the binding is reached by.
- `changed next`, of a binding to the sibling after, runs the `for` for
  a node whose sibling after had the event, or which has another sibling
  after it than it had. That sibling is visited after the node whichever
  way the `for` goes, so its events count like the node's own: the next
  time the `for` runs. The `for` need not go along the tree.
- `changed prev`, of a binding from the sibling before, is the same for
  that sibling: the `for` runs for a node whose
  sibling before had the event, also in the same pass, or which has
  another sibling before it than it had (one came, went or was moved).
- `changed (: C.f)-[Relation]->(name)`, in a `for` that goes `bottom
  up`, is the event of any of the node's children (no binding stands
  for them in the head, so a pattern says it), also one the `for` has just
  caused in a child; a child that comes or goes is one too. No binding
  goes with it: a node reads its children in an edge loop,

  ```
  for n: mut Node bottom up Under
      on changed n.own, changed (: Node.total)-[Under]->(n) {
    n.total = n.own
    for (child: Node)-[Under]->(n) { n.total += child.total }
  }
  ```

  which it may though the `for` writes `total`: where a `for` goes
  along a tree, the other end of the tree's edges it visits has been
  visited (the children `bottom up`, the parent `top down`).
  In a `for` that goes `top down` the children are visited after the
  node: their events count for it the next time it runs, like its own.
- A binding along another tree than the one the `for` goes along (or of
  a `for` that goes along none) has its events too,
  `(e)-[Over]->(under: Box) ... on changed under.w`: they count the next
  time the `for` runs, since nothing says which of the two is visited
  first.
- An event that counts the next time is not lost, and no entity reads
  an old value for it: what a `for` reads of another entity where its
  order says nothing (a sibling after, a child `top down`, along another
  tree) it may not change. Where one thing is to follow from another in
  the same frame both ways, that is two `for`s, each reading what the
  other writes, in a `loop` until neither has anything to do
  (`loop { let a = for ... { }  let b = for ... { } } until a + b == 0`).
- `changed` means changed: a write of the value a field has is no
  event. So passes that feed each other (as in `lib/layout.ent`,
  where sizes go up the tree and room comes down) settle by themselves,
  each running only as long as something still gets another value.
  (Compared where the field is written, and only for fields some `for`
  reacts to. A text is not compared: writing one counts.)
- A binding several arrows up has its events too
  (`(b)-[R]->()-[R]->(far: C) ... on changed far.x`): the `for` runs for
  an entity when what it finds there changed, and when an entity on the
  way was put under another parent, since it then finds another; with
  a `*`, also when one on the way lost what the `*` asks for, or got it
  (also for the one arrow `-[R*]->`, unless the relation says that every
  parent has the component).
- What a node sees through the binding also changes when the node is
  given another parent: `connect (node)-[Under]->(other)` is such an event
  for `node`, whether a system or the host connects it, and the `for`
  places it and everything below it again the next time it runs.
- Such a `for` goes only where the events lead: to the nodes that had
  one, and from each node it changes down to its children; over an
  unsorted tree also on to the sibling after (a trigger on the sibling
  before's) and, `bottom up`, to the parent (a trigger on a child's),
  with the nodes that have no parent last. Its time
  follows the number of nodes it comes to, not the tree's size: at a
  million nodes, moving one takes 5 us where placing all of them takes
  630, and 4 against 235 where the tree is `sorted` (`bench/RESULTS.md`,
  the scene graph). Per node it comes to it costs far more than a pass over all of
  them does, though, since it jumps where that reads on: once more than
  a node in a hundred or so is placed again, the `for` without `on` is
  the faster one, up to four times where most of the tree moves.
  In `lib/layout.ent` every pass is such a `for`: with 90,000
  boxes of which one is another height each frame, a frame takes 18 us,
  against 1,500 going through all of them (`bench/boxes`).
- Over a `sorted` tree the events are followed by its rows where the
  `for` goes `top down` with one arrow to the parent and triggers on
  itself and on that; with a trigger on a child or a sibling, `bottom
  up`, with no arrow up, with arrows that go on or a `*` to a component
  not every parent has, or `bfs` or `dfs`, they are followed in a
  depth-first order that is worked out and kept until the tree changes
  (and everything is still gone through by the rows).
- It goes through the whole tree instead, running its body where a
  trigger fired: where a trigger's event log has capacity 0 or has lost
  events, on its first run, with events for more than a sixteenth of
  the tree, and where more than 256 nodes got or lost a child or a
  sibling since it last ran. (And with a way up that has two `*` along
  a `sorted` tree.) That saves the body, not the walk.
- It runs on one core.

Not yet: combining into an ancestor needs the `for` to go along
that tree.

A cascading `for` visits one entity after another, with one exception:
over a `sorted` tree in one archetype, built with parallel loops
(`tools/ent --parallel`), the entities of one depth are visited on all
cores where the body only reads and writes the entity and what is above
it (fields, what arrows bind, `+=` into an ancestor, reads of uniques and of
other entities), the archetype has room for a million entities and the
depth holds 32,768 or more. The result is the same to the bit: what
children send to a parent is still added in their order. Over a `sorted`
tree in several archetypes the same holds for each archetype's entities
of a depth.

## Statements

- `let name = expr`: an immutable local.
- `var name = expr`, `var name: type = expr`: a local that can be assigned,
  with `=`, `+=`, `-=`, `*=`, `/=`, `%=`, `&=`, `|=`, `^=`, `<<=`, `>>=`,
  `min=`, `max=` (a text with `=` and
  `+=`). It has the type of the value it starts with, or the one written:
  `var best: i64 = 0`, `var line: text[30] = ""`; one that starts with a
  text written out, `var line = ""` or `"{n}:"`, is a `text` of any
  length (it needs `import text`; without, it says its capacity). See
  Vars below.
- `binding.field = expr`, and `+=`, `-=`, `*=`, `/=`, `%=`, `&=`, `|=`,
  `^=`, `<<=`, `>>=`, `min=`, `max=`.
- Uniques: `Clock.frame += 1`, `Score += 10` (the shorthand's value).
  Outside a `for` this reads and writes; inside one `+=`, `-=`, `min=`
  and `max=` accumulate (combined when the query ends, in a fixed
  order; whole numbers, which come to the same in any order, and the
  least and the greatest of fractions (IEEE-754's, -0 under +0, a NaN
  wins and is the one NaN, quiet and without a sign, whatever NaN came:
  the same bits on every path), which do too, each thread for itself where there are many, and
  those at the end), and `=` sets it to what the last entity that sets it gives, in
  the order of the `for`, when the `for` ends: a number, a bool, an enum
  or an entity (`for b: Box with Main { View.h = b.h }`). Read in the
  same `for`, it is as it was before.
- A running sum: `let first = Laying.stubs += s.meets` in a `for`
  accumulates as above, and `first` is what the field had come to before
  this entity's value: what it held when the `for` started, with the
  values of the entities before this one, in the `for`'s order
  (archetype after archetype, then row). So where each entity's stubs
  start among everybody's, or its place among those that have something
  (`let place = Kept.count += 1` under an `if`). Also `-=`, `min=` and
  `max=`; of whole numbers, in the body of the `for` or an `if` of it (not
  a loop of it, nor a `for` inside it), and nothing else in the `for`
  reads that field or accumulates into it. One entity after another the
  field is summed into as it goes; on many cores and on the GPU in two
  passes, the values first, then a scan of them, then the body, with the
  same result (a sum made of another, as `slot` of `first` above, takes
  a pass after it, which reads what the first added from its scan). Not in a `for` that takes turns, where the unique is
  read and written as it is, nor in one along a tree or `by` a field.
  In a reactive `for`, the entities before this one are those it runs
  for this time, in the order of their rows.
- Another entity: `Hull(target).hp -= damage` (also `+=`, `min=`, `max=`)
  combines into its field when the query ends; reading one may find nothing,
  so it is `if let hp = Hull(target).hp { ... } else { ... }`. So is a
  read through an `optional` binding (`if let x = prev.x`). Several go
  into one `if let` with `, let` between them
  (`if let x = prev.x, let w = prev.w { ... }`): the first block runs
  where all are there.
- `connect (a)-[Synapse { weight: 0.5 }]->(b)` adds an edge from `a` to
  `b` (`connect (a)-[Follows]->(b)` without fields); a node is any
  expression that gives an entity, and arrows can go on, each an edge:
  `connect (side)-[Inside]->(root)<-[Inside]-(rest)`. Outside a `for` it is there
  for the next `for` and everything after; inside one, when the `for` ends
  (at most once per entity; not inside an edge loop). A system that
  connects in a loop outside a `for` sorts the edges once, before its next
  `for` or when it ends, which is also when a tree is found to have a
  cycle. Giving an entity of a tree another parent takes no room in the
  tree's capacity: a tree with as many edges as it may have can still be
  changed.
- `spawn { Position { x: 1.0, y: 0.0 }, Velocity { dx: 2.0, dy: 0.0 } }`
  creates an entity; as an expression it returns its id
  (`let id = spawn { ... }`). An entry of its list may be an `if` that
  says which components it is (`if i == 0 { Gold } else { Lives, Tint {
  rgb: 0xff0000 } }`, with no comma needed after it), or a prefab with
  what it is given (see Prefabs below); a component listed again takes
  the later values. Every way through is a spawn of its own, so which
  components an entity can have is still known when the program is
  compiled.
- `if cond { ... } else if cond { ... } else { ... }`.
- `for i in a..b { ... }` runs its statements with `i` = `a`, `a + 1`, ...
  `b - 1` (not at all if `a >= b`). The bounds are integers of one type,
  which `i` has too; literal bounds take the other bound's type, two
  literals count in `i32`. Loops nest.
- A counted `for` in a system can have `for`s over entities in it, and
  runs them so many times: once for each layer, with the count in the
  filter (`for z in 0..3 { for b: Box, l: Layer where l.z == z { ... } }`),
  or in rounds, where a reactive `for` reacts each time to what has
  changed since the time before, and does nothing in a round that has
  nothing new for it. A system with such a loop is not fused with others.
- An `if` in a system can have `for`s over entities in its branches too,
  which run or do not (`if Inspector.on { for b: Box { ... } }`). A
  reactive `for` there reacts, when it does run, to all that has changed
  since it last did.
- `loop { ... } until cond` runs its statements, and again until the
  condition holds after them (at least once); a var they assign goes
  round with it, and the condition can ask what they named with `let`.
  In a system it may hold `for`s over entities, as a counted `for` may:
  rounds until one changes nothing.
- `while cond { ... }` runs its statements for as long as the condition
  holds before them (not at all, if it does not at first).
- `break` leaves the loop it stands in, a counted `for`, a `while` or a
  `for` over edges (`for (e)-[R]->(v)`), there and then: nothing after
  it in the body is done, nor any turn after. In a loop inside a loop it
  leaves the inner one; a var keeps what it had come to. Not in a `for`
  over entities (which has no order to stop in) nor in `loop .. until`.
- `continue` goes on with the next turn of the loop it stands in (the
  same loops): nothing after it in this turn is done
  (`for (e)-[l: Link]->(v) { if l.w < 0.5 { continue } ... }`).

  ```
  var found = false
  for (u)-[Link]->(e) {
    if let du = Depth(u).d {
      if du == level {
        found = true
        break
      }
    }
  }
  ```
- All three loops can stand in the body of a `for` over entities, and
  run there for the entity it is at (`for i in 0..c.n { c.sum += i }`).
  Such a body runs only for the entities that have what the `for`
  binds, where otherwise it may run for all with its writes left out.
- What such a loop sends to another entity or adds into a unique is sent
  once for each of its turns, and lands when the `for` over the entities
  ends: in the order of the entities, and for one entity in the order of
  the turns. An edge may be connected there too, and in a `for` over
  edges: the edges are there when the `for` over the entities ends, in
  the same order.

  ```
  for me, i: Infectious, c: Chance {
    for stub in c.first..c.first + c.today {
      let who = whose(stub)
      if who != me { Hazard(who).left -= i.rate }
    }
    for (me)-[Housemate]->(m: Person) {
      connect (m)-[ToldBy { met: Clock.day }]->(me)
    }
  }
  ```

  So also where loops of the body in more than one place send to the
  same field (or the same fields together, as below) by the same rule:
  all in the order of the entities, and for one the order of its turns,
  whichever loop they came from. Where nothing else in the `for` reads,
  sets or sends to that field (or reads that unique), but those, each
  value lands where it is sent on one thread, which comes to the same.
  Otherwise, and on many threads (`--parallel`), what is sent is kept on
  lists that are as long as they must be (every slice of the entities
  has its own; built with `--parallel`, one for each of 64 groups of the
  entities sent to, by their slots) and combined when the `for` ends,
  those for each entity one after another (the groups at once on many
  threads, where many were sent and changing the field starts nothing
  else): the same sums to the last bit, on any number of threads. Values sent one right after another to fields of one
  component of the same entity by the same rule (`Pull(o).fx += a
  Pull(o).fy += b`) go on one list together, as one entry, and are
  combined together. Not in a `for` that goes along a tree, nor in one
  that waits for changes but for whole numbers sent with `+=`, `-=`,
  `min=` or `max=` where it is walked in the order of the rows (see the
  reactive `for` above); and a value is not sent from a loop inside a
  `for` over edges (a `for` over edges sends once for each edge).
- A `for` over entities gives a number where the value of a statement
  is worked out (of a `let`, a `var`, an assignment, the condition of a
  `loop` or a `while`): how many entities its body ran for (an `i32`;
  those a `where` or the triggers left out are not counted).
  `let hit = for h: mut Hull where h.hp < 0.0 { ... }`,
  `total += for ... { }`, `until (for ... { }) == 0`. It runs where it
  stands, before the rest of the value is worked out; not in an `if`
  that gives a value, of which only one branch is. So rounds end
  when no `for` has anything left to do,
  `loop { let placed = for ... { }  let floated = for ... { } } until
  placed + floated == 0` (as `lib/layout.ent` places what floats,
  however deep).

### Vars

```
system steer() {
  for g: mut Ghost {
    var best = 1000000
    var dir = g.dir
    if !wall(Maze, g.col + 1, g.row) {
      let d = distance(g.col + 1, g.row, Player.col, Player.row)
      if d < best { best = d  dir = 0 }
    }
    // ... and the other three ways
    g.dir = dir
  }
}

world {
  var pellets = 0
  for i in 0..868 {
    if Maze[i] == '.' { pellets += 1 }
  }
  Left = pellets
}
```

A `var` lives to the end of the block it is declared in, like a `let`.
It may be assigned in that block and in the `if`s (also `if let`) and
counted `for`s inside it; after an `if` it holds what the branch that ran
left in it, after a loop what the last round did.

- A `var` declared in the body of a `for` over entities is that entity's
  own: every entity starts with a fresh one.
- A `var` from outside a `for` over entities can be read in it but not
  assigned: every entity would assign it, in an order that is not the
  program's to choose. What entities add up, or what one of them has,
  goes into a unique (`+=`, `-=`, `min=`, `max=`, `=`).
- A `let` keeps the value a var had where the `let` was made.
- A var is not storage: the compiler follows its values, and reading and
  assigning one cost what the values cost.

Not yet: assigning, inside an edge loop, a var from outside it; and vars
in a branch of an `if` that gives a value, which is made of `let`s.

## Expressions

Literals (`1`, `2.5`, `1e8`, `true`), locals and parameters, `binding.field`,
`Unique.field`, `Unique` (shorthand), `- ! ~`, `* / %`, `+ -`, `<< >>`,
`&`, `^`, `|`, comparisons, `&&`, `||` (in that order of precedence, all
left-associative),
`min(a, b)`, `max(a, b)`, `expr as T`, and
`if cond { let ...; value } else { value }` (also with `else if cond
{ value }` between). A literal takes the type of the
operand it meets (`x * 2` is an f32 if `x` is); on its own an integer is an
i32 and a float an f32. There are no implicit conversions. Floats compare
as IEEE 754 says: not a number is unequal to everything, itself too (`x
!= x` is true of it alone), and neither below nor above anything.

`a && b` works out `b` only where `a` is true, and `a || b` only where `a`
is false, as `if a { b } else { false }` and `if a { true } else { b }`:
so `d != 0 && n / d > 2` does not divide by nought, `i < len(rows) &&
rows[i].x > 0` reads only a row there is, and a number at random on the
right (a call of a fn) is drawn only where it counts. (A right side of
numbers, names and fields, without a call, an index or a division, is
worked out in any case: that costs less than a branch, and comes to the
same.)

An integer may be written in hex (`0xff8800`): the bits of the type it
takes, so `0xff` is an i8 (all its bits, the number -1) and a ninth bit
does not fit one. It is never a float.

### Whole numbers

```
fn fixed_mul(a: i32, b: i32) -> i32 {      // 16.16 fixed point
  ((a as i64 * b as i64) >> 16) as i32
}
fn fine(angle: u32) -> i32 { (angle >> 19) as i32 }

component Thing { flags: i32, angle: u32, shade: u8 }
for t: mut Thing {
  t.flags &= ~0x04
  t.angle += 0x40000000        // a quarter turn; a whole one is nought again
  if t.flags & 0x10 != 0 { t.shade = 255 }
}
```

- `i8`, `i16`, `i32`, `i64` have a sign; `u8`, `u16`, `u32`, `u64` have
  none, and hold nought to 255, 65535, 2^32 - 1, 2^64 - 1.
- `+`, `-` and `*` keep the low bits of what they come to, in every one
  of these types: one more than the most a type holds is the least it
  holds (`250 as u8 + 10` is 4). `-x` of a number without a sign is what
  added to `x` gives nought.
- `&`, `|` and `^` take two whole numbers of one type bit by bit: where
  both have a bit, where either has, where just one has. `~x` is `x` with
  every bit turned over. They come after a shift and before a comparison,
  `&` before `^` before `|`: `flags & mask == 0` asks of `flags & mask`.
- `x << n` and `x >> n` move the bits of `x` up and down by `n` places,
  and are of the type of `x`; `n` is any whole number. Moving down, the
  bits that come in are the sign's for a number with one (`-256 >> 4` is
  -16) and noughts for one without. Of `n` the low bits count, as many as
  say a place in `x`: a shift of an `i32` by 33 is one by 1. Shifts come
  after `+` and before `&`.
- Dividing, the remainder, comparing, `min`, `max` and a value's text
  (`"{angle}"`) are of the number as its type reads it: `0xf0000000 as
  u32` is more than `1`, and as an `i32` it is less.
- A number with a sign and one without are not computed with together,
  and neither goes where the other is expected: `as` says which it is to
  be. To a type of more bits `as` fills in the sign's bits for a number
  that has a sign and noughts for one that has none; to one of fewer it
  keeps the low bits; to one of as many, all of them (`-1 as u32` is
  2^32 - 1). A float is cast to and from both.
- A literal takes a type without a sign like any other (`let top =
  4000000000 as u32`, `shade: 255`), and is an error where it is more
  than the type holds. One above 2^63 - 1 is written in hex.
- `let (hi, lo) = mul_wide(a, b)` multiplies two `u64` to all 128 bits
  of what they come to: the high 64 and the low 64 (`lo` is `a * b`).
  It is built in, and gives two values, as a fn may; one instruction on
  most machines, but not one a loop over many runs on several at once.
- A number without a sign may say which row of a table or a buffer, and
  which byte of a text.
- For C a `u32` is a `uint32_t`, and so the others.

Not yet: `for i in a..b` over numbers without a sign, and a tree `ordered
by` a field that is one.

## Assets

```
asset face = "Roboto-Regular.ttf"
asset walk = "walk/step*.png"
asset "sounds/hit.wav"

world {
  Face = font(face, 24)
  for file in walk { ... picture_load(file) ... }
}
```

An asset is a file the program needs when it runs: a font, a picture, a
sound.

- It is declared at the top level of the program or module that uses it,
  by its path from the folder of that file (no `..`, not a whole path),
  and is there when the program is built: a missing file is an error
  then, not a font that is not there when the program runs.
- With a name (`asset face = "..."`) the name is the text that names the
  file, wherever a text goes: `font(face, 24)`. It belongs to its module
  like a fn (`kit::face`). Without one the program names the file as it
  is declared.
- With a `*` in the file's name (not in a folder's) it is every file
  there is of that name, and the name is a list of them: a table of
  texts (`walk[i]`, `len(walk)`, `for file in walk { }`), in the order
  of their names, numbers in them by how much they are (`step2.png`
  before `step10.png`). No such file is an error. Files whose names
  start with a `.` are not among them.
- `ent build` copies the declared files to where it writes the program,
  with their folders, where the program finds them; `ent build --embed`
  puts them into the program itself, so that it is one file (as they
  are, of any size). A file on its own (where the program is started,
  next to its source under `ent run`, next to the program) comes before
  the one in the program.
- Two files in different folders cannot be the same asset name in one
  program.
- A file that is not declared is still found by its name, where it is;
  only nothing takes it along.

## Text

```
component Label { name: text[30] }
unique Title: text[62]

system describe() {
  for l: Label, h: Hull where l.name != "" {
    Title = "{l.name}: {h.hp} hp"
  }
}
```

`text[N]` holds up to N bytes (1 to 4094) and how many it holds. It is a
plain value like a number: stored in the column itself, copied whole, with
no lifetime, so a field of it costs its capacity for every entity (N plus
two bytes for the length, rounded up to 16). It is the type for bytes as
well as for text: any byte may be in it, nothing ends it.

- `"..."` is a literal, with the escapes `\n \t \r \0 \\ \" \' \{ \}` and
  `\xHH`. Put into a field or a unique it takes that capacity (and must
  fit); on its own (`let s = "abc"`) it is as long as it is.
- `"{value}"`: an expression in braces is put in as text. A text as it
  is; a bool as `true` or `false`; an integer in decimal; a float with up
  to six decimals, rounded (`0.25`, `2.0`), from 9e12 on without them,
  from 9e18 on as `big` (`inf` for infinity, `nan`).
- `a + b` joins two texts into one that holds both; `t += u` joins and
  stores.
- A text goes into a field, unique or parameter of another capacity:
  widened, or cut to the bytes that fit. `t as text[N]` does the same in
  an expression.
- An `if` that gives a text gives one that holds what either branch gives:
  `let s = if h > 2.0 { "tall" } else { "very small" }` is a `text[10]`, or
  a text of any length in a file that imports `text`.
- `a == b`, `a != b` compare texts of any capacities, byte for byte.
- `len(t)` is the number of bytes (an `i32`); `t[i]` is byte `i` (an `i8`;
  0 past the end). `'a'` is a byte literal, with the same escapes.
- In the C header a text column is an array of `ent_textN`, a struct of
  `uint16_t length` and `char bytes[N]`, not terminated; C that writes one
  keeps the bytes past `length` zero. A text cannot be a parameter of a
  schedule a C host calls or of an extern system yet; an extern fn or proc
  takes one.

Text has no order (`<`) yet, and its bytes cannot be changed one by one.
Search and slices are fns of the module `text`, over texts of any length
(below).

### Text of any length

```
import text
component Page { words: text }
unique Title: text
fn longer(a: text, b: text) -> text { if len(a) > len(b) { a } else { b } }
```

`text` without a capacity holds as many bytes as it is given. A field or
a unique of it costs eight bytes in its column; the bytes are the
world's, apart from the columns: what is assigned to the field is copied,
and what the field held is given back, as it is when the field's
component is removed or its entity destroyed.

- A literal put where a `text` is expected is one, however long, and a
  `text[N]` goes where a `text` is expected as it is; a `text` where a
  `text[N]` is expected is cut to the bytes that fit (`t as text[N]` in
  an expression, `t as text` the other way).
- `len(t)`, `t[i]`, `a == b` and `a != b` (with a text of either kind)
  are as for a `text[N]`.
- `a + b` with a `text` on either side joins them into a `text`, and
  so does a `text` put into one (`"<{t}>"`); `t += u` joins and stores.
  What joining makes is nobody's: the world keeps it until the schedule
  that runs is done, and a field that is given it takes its copy. (What
  is joined right where a field is given it, `t.words = a + b` or `+=`,
  is made as the field's own: nothing is kept for it.) What is kept is
  cut from rooms of the thread that made it, one after the other, and
  given back all at once: a text joined costs its copy, not an
  allocation of its own.
- A fn or proc takes and gives them: a literal, a `text` it was given,
  one it joined, or a `text[N]` of its own, which is then kept like a
  joined one. An extern fn or proc
  takes one as `const ent_text *`: a `uint32_t length` and the bytes
  after it, with a 0 after them (which does not count). So does an
  extern system, and a schedule from a C host that runs it (no address:
  a text without bytes).
- An extern fn or proc may give one back (`-> text`; not a `text[N]`):
  in C `const ent_text *`, a block it makes with `ent_text_new(length)`
  and fills (the 0 after the bytes is there already), one it was given,
  or `NULL` for none. What it makes is kept as a joined text is, so a
  field that is given it takes its copy. `ent build` knows that
  `ent_text_new` changes nothing a fn gives back, and `--check-externs`
  compares such results by their bytes. (Not yet from a proc that only
  rank 0 calls, on many ranks.)
- The module `text` has fns over them (`find(t, what, from)`, where
  `what` is in `t` first from byte `from` on, -1 where it is not;
  `slice(t, from, to)`, the bytes from `from` up to `to`, not that one;
  `lower(t)`, A to Z as a to z), extern fns in its C
  (test/Integration/text_extern.test takes the links out of a page with
  them).
- The module `regex` (devices/regex.ent) matches patterns as JavaScript
  writes them: `regex_matches(t, "^\\d{4}-", "i")`, `regex_find` and
  `regex_end` (where the first match from a byte starts and ends),
  `regex_error` (why a pattern is none). It follows every way at once, so
  no pattern takes longer than the text times the pattern; it has no back
  references and no looking ahead or behind.
- The module `js` (devices/js.ent) runs JavaScript in contexts of
  QuickJS-ng (devices/quickjs): `js_open(memory, seconds)` (limits on each
  entry), `js_eval`, `js_failed`, `js_set`/`js_get` (globals as JSON),
  `js_module` (what `require` gives). A script's `host(kind, data)` is a
  promise the program answers: `js_poll` hands over the calls (and fires
  timers), `js_answer` resolves or rejects one, `js_pending` says what is
  left. Procs only, on the main thread; no files or network but what the
  program answers (test/Integration/js_device.test).
- When `main` is done, what fields and uniques still hold is given back.
  (A C host's world keeps what it holds.)
- A value of it is what a field holds or a literal is, seen, not a
  copy: a `let` or a `var` does not keep the text of a unique or of a
  `mut` binding, which may be given another while it is there. (`t as
  text[N]` is a copy; so is what is joined, `"" + t`.)
- A `var` of it grows as it is joined to (`var all = ""`, then
  `all += line + "\n"` in a loop): it holds what joining made, kept as
  that is, till the schedule is done. Where nothing else has its old
  text (no other name, no fn it was given to that gives a text back,
  unless as `mut text`, see Fns, and no proc; read before is fine, by
  `find` and the like too) it grows where it is, given room twice its
  length when it is copied (from 256 bytes on), so a text made of n
  pieces costs time and memory in proportion to its length, not n
  copies of it; otherwise each `+=` is a copy of all it has. One that a
  loop adds to and that began as a text something else may have (`var all
  = t`, a fn's argument) is copied where it is first added to, and grows
  from there. A field that is given it takes its copy.
  Where a `+=` in a loop copies all of its text at every turn (something
  else may have the old one, or it is a field that is added to, which
  keeps no room for more) `ent build` says so in a remark, and what to do instead; `--no-text-remarks` leaves these
  out. (Not in a loop of a known few turns; and not in a `for .. in turn`
  that adds to a unique, for which there is no better way.)
- In the C header such a column is an array of `const ent_text *` (none:
  no bytes), which C reads and leaves to the program to change.
- The module `text` keeps the bytes (`devices/text.ent`, with its C): a
  module that has a `text` says `import text`. A program run with
  `ENT_TEXT_REPORT` set says at its end how many texts fields held.

### Assertions in a program

`assert expression`, `assert near(actual, expected, tolerance)` and
`assert let name = Component(entity).field` stand in a system or a proc
too, outside a `for` or in one:

```ent
system no_more_than_full() {
  for h: Health { assert h.hp <= h.full }
}
```

- Where it does not hold the program stops, as at the checks the compiler
  makes itself: after what it wrote, on stderr, where the `assert` is and
  how it is written, `ent: fight.ent:12:18: does not hold: assert h.hp <=
  h.full`, and exit status 3. It does not say the values.
- The file is named from the folder of the program's own file, and one
  from elsewhere (a library's module) by its name alone, so the message is
  the same wherever the program was built.
- It is there in every build: there is no switch that leaves asserts out.
  What is asked only while a program is worked on goes in a system of its
  own, which that program's `main` runs and the others' do not.
- It does not keep a `for` from many threads (`--parallel`). Where it
  fails for several entities at once it is said once; of different
  asserts in one `for`, which one is said may differ from run to run.
- In a test, an `assert` in a system or proc that is run stops the case,
  which fails and says where; only the test's own asserts count as
  executed. A property is tried with simpler inputs that stop for the same
  reason (Shrinking counterexamples).
- The debugger (`ent run --debug`, `ent test --debug`) pauses there before
  the program ends: `current` is the entity that does not hold.
- Not in a `fn`, which only computes, nor in a `for` of a `gpu system` or
  a proc called there: the GPU cannot stop the program.

`assert` begins a statement, so nothing a program declares can be called
so there.

## Tests

`test` declares a named case in a file run by `ent test`. Its name is a
nonempty, single-line string literal, unique in that file. Names cannot
contain interpolations. Define any helpers or import the modules they
belong to before the tests that use them.

```ent
component Position { x: f32 } capacity 8
prefab point(x: f32) { Position { x: x } }

test "a point keeps its initial position" {
  let point_id = spawn { point(3.0) }
  let count = for e, p: Position where e == point_id {
    assert p.x == 3.0
  }
  assert count == 1
}
```

The body runs as a system. It can declare local bindings, call functions
and procedures, construct entities, read and change the world and query it.
Normal capacity rules apply.

### Scenarios

For tests that exercise systems or schedules, use an optional `given`
block followed by one `when` and one `then`. The blocks share a local
scope. Bindings inside nested loops or branches keep their usual scope.

```ent
unique Score: i32
system add(amount: i32) { Score += amount }
schedule turn(amount: i32) { add(amount) }

test "points accumulate over two turns" {
  given {
    Score = 2
    let points = 3
  }
  when {
    run add(points)
    let halfway = Score
    run turn(points)
  }
  then {
    assert halfway == 5
    assert Score == 8
  }
}
```

Set up the world in `given`. Use prefabs and procedures to share setup
between cases. Both `given` and `when` can call functions and procedures.
Only the top level of `when` accepts `run`. Each call runs the named system
or schedule once in the same world, in source order. Parentheses are
optional for zero arguments. Declare or import targets before the test.

Put assertions in `then`. It can query the world, compute local values and
call functions. World changes, procedure calls and further runs are
rejected. For a simple test, keep the flat body shown above.

### Property tests

A `property` runs the same scenario with generated inputs. It shares
the file and name rules of `test`. All three phases are required.
Declare at least one generated input or call a generator procedure in `given`.

```ent
property "a bounded difference is nonnegative" {
  given {
    let low = any(i32, -100, 100)
    let high = any(i32, low, 100)
  }
  when {
    let difference = high - low
  }
  then {
    assert difference >= 0
    assert difference <= 200
  }
}
```

Use `any(bool)` or `any(type, lower, upper)` with `i32`, `i64`, `f32`
or `f64`. Both bounds are inclusive. They must be finite and ordered,
and may depend on earlier inputs. Equal bounds give a constant.
A declared function called `any` takes precedence over the generator.

The first trial chooses all lower bounds and false. The second chooses
all upper bounds and true. The third uses zero for each numeric range
containing it. Other draws use the seeded random stream for that trial.
The runner samples combinations, so it may miss some corner cases.

```sh
ent test --properties-only --cases 500 --seed 42
ent test --seed 42 --case 17 --exact "a bounded difference is nonnegative"
```

The default is 100 trials per property, including the boundary trials.
Each file compiles once. Each trial starts a fresh process with normal
imported world initialization. Each must execute an assertion.
A failure stops that property and prints its generated values, seed,
one-based case number and a replay command. Other properties and tests
still run. Counts in the summary refer to declarations.

A seed is an unsigned 64-bit integer. The runner picks one for each
invocation unless supplied. `--case` requires `--seed`, skips ordinary
tests and runs only that trial of each selected property. Use the same
source, toolchain and external data for replay. The seed controls the
generators only. A JSON failure record includes `seed`, `case` and
`inputs` as ordered pairs of names and displayed values.

### Generating entities and relations

Draw a population size and use a counted loop to build it. Each visit to
a generator draws a value. A `generator proc` can draw its own inputs and
use ordinary ent-lang operations such as `spawn`. Pass the components it changes
as mutable parameters, just as for a regular procedure.

```ent
component Player { points: i32 } capacity 12
tag Active capacity 12
component Team { score: i32 } capacity 2
relation (Player)-[PlaysFor]->(Team) tree capacity 12

generator proc player(players: mut Player, active: mut Active) -> entity {
  let points = any(i32, 1, 100)
  let playing = any(bool)
  if playing {
    spawn { Player { points: points }, Active }
  } else {
    spawn { Player { points: points } }
  }
}

property "every generated player has a points value" {
  given {
    let count = any(i32, 0, 12)
    let red = spawn { Team { score: 0 } }
    let blue = spawn { Team { score: 0 } }
    for i in 0..count {
      let member = player(Player, Active)
      let team = any(entity, red, blue)
      connect (member)-[PlaysFor]->(team)
    }
  }
  when {}
  then {
    let total = for p: Player { assert p.points >= 1 }
    assert total == count
  }
}
```

`any(entity, red, blue)` draws one of the supplied entity handles. Supply
at least two choices. The expressions are evaluated before selection.
Use live handles with components suitable for the relation. Reports show
the zero-based choice as `team.index`, so 0 means red and 1 means blue.
Repeated draws in a trial are numbered in execution order, starting at
`points[0]`. Choose bounds that fit all component and relation capacities,
including entities already created by imported worlds.

Define generator procedures with their bodies in the test file before
use. They can call earlier generator procedures. Use draws and generator
calls directly in `given` or a generator procedure, including inside counted
loops. Keep them outside branches and entity queries. Draw the boolean
first, then branch to choose a prefab or component combination. Make
connections in `given`, where normal system operations are available.

See [the team scoring property](../examples/testing/teams_test.ent) for a
system that follows the generated edges and filters players by tag.

### Shrinking counterexamples

When an assertion fails, the runner tries to simplify the inputs. Each
attempt runs the compiled property in a fresh process. The runner accepts
a change only if the same assertion fails at the same line and column.
Where a system stops the program (an `assert` of its own, no room for
another entity), it accepts a change if the program stops with the same
message.
It skips shrinking for invalid generator bounds, early exits and cases
that execute no assertions.

For example, this intentionally failing property has a threshold at 7.

```ent
property "threshold" {
  given { let n = any(i32, 0, 100) }
  when {}
  then { assert n < 7 }
}
```

With `ent test --seed 42 --case 2 --exact threshold`, the upper-bound
trial generates 100. The runner reduces it to 7, reports the assertion
with that value and prints both sets of inputs. Use the printed replay
command to repeat the search or add `--no-shrink` to see the original
failure. The JSON report preserves `inputs` and `original_message` and
includes `shrunk_inputs`, `shrink_attempts` and `reductions`.

Zed and VS Code automatically remember the last failure for each property.
From the terminal, opt in with `--remember` and replay by file and title.

```sh
ent test --remember example_test.ent
ent test --replay --exact threshold example_test.ent
```

The cache stores only the seed and case number, keyed by file path and title.
Replay uses the current generator and repeats shrinking. Changes to the
generator can change the inputs. Moving the file or renaming the property
changes its cache key.

The search tries false for booleans and the legal value closest to zero
for numbers. It then bisects integer magnitudes or representable floating
point values. Later inputs are clamped to their recalculated bounds.
Reducing a population can remove loop iterations. The runner matches
the remaining draws by their source locations and skips removed draws.
The search revisits inputs after a successful pass. For interacting inputs
or discontinuous failures the result may still have a smaller counterexample.

Use `--shrink-limit 50` to cap the number of attempts per failure. The
default is 256. Each attempt has a two-second timeout. Shrinking repeats
any external effects of the property, so use `--no-shrink` for tests that
cannot safely repeat those effects.

### Debugging programs

Run a saved file containing `main` with the native debugger.

```sh
tools/ent run --debug examples/hello.ent
```

At the first `Before schedule` prompt, type `world` to see
`clock.Time.frame = 0`. Type `s` to enter the clock system, then `n` to
finish the schedule. Type `world` again to see frame 1. Use `c` to run
the remaining frames or `q` to stop the program immediately.

The debugger pauses before and after each schedule call in `main`,
including each iteration of a loop. The initial world is ready at the
first stop. Use `s` to follow statements inside systems and procedures
or `n` to advance to the next schedule checkpoint. Use `where`, `locals`,
`print NAME`, `current` and the world inspection commands in the table
below. Schedule checkpoints clear the previous system's local bindings.

Where the program stops itself (an `assert` that does not hold, no room for
another entity) the debugger says `Failed check` and pauses at that
statement, with the world and the locals as they are there. `c` and `q`
then end the program with exit status 3, as without the debugger.

This mode runs a serial native executable. Arguments after `--` go to
the program as usual. The debugger reads commands from standard input
while paused. Continuing runs to the next breakpoint or program exit.
End of input clears breakpoints and resumes execution. In a program, `q` exits immediately,
even inside an unbounded loop. In a test, `q` lets the suite finish.

### Source breakpoints

Use `--break` to run directly to a line in a program or a selected test.
Line numbers start at 1. Repeat the flag to set multiple breakpoints.

```sh
tools/ent run --break 14 examples/hello.ent
tools/ent test --break motion.ent:8 --filter "two half steps" examples/testing/motion_test.ent
```

At the motion breakpoint, type `current` to see the ball at `x=2`.
Enter `c` and inspect it again at `x=5`. Type `delete 1` and then `c`
to finish the test. A breakpoint stops before a statement each time it
executes, including on repeated loop iterations. A schedule or test
`run` breakpoint stops on entry. Assertions stop at the check.

At a prompt in `ent run --debug` or `ent test --step`, type `break 14`
to set a breakpoint in the file currently displayed. On the command line
a bare line number refers to the input file. For an imported file use
`break clock.ent:33`, a longer path if the filename is ambiguous, or
an absolute path. At the prompt, enter paths containing spaces without
quotes. Blank lines, comments and pure function bodies have no stops.

Breakpoints set at the prompt last for the current process. Each test
case or property trial starts a fresh process with its command-line
breakpoints. For properties use `--seed` and `--case` to focus on one trial.

### Debugging tests

Run `ent test --debug` to pause on a failed check, also on one in a system
that a test runs. Use `--step` to pause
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
procedures such as `make_ball`.

| Command | Effect |
| --- | --- |
| `help` | List commands. |
| `break [FILE:]LINE` or `b` | Set a breakpoint. |
| `breakpoints` | List numbered breakpoints. |
| `delete NUMBER` | Remove a breakpoint. |
| `clear` | Remove all breakpoints. |
| `where` | Show the current source location and line. |
| `world` | Show unique values and live entity counts by archetype. |
| `uniques` | Show only unique values. |
| `entities [Component]` | List up to 20 live entities, optionally filtered by component or tag. |
| `more` | Show the next page. |
| `entity ID` | Inspect a live entity by number, such as `0` or `#0`. |
| `locals` | List the visible bindings at this stop. |
| `print NAME` | Inspect one binding, such as `print dt` or `print p`. |
| `current` | Show the entity visited by this query, even if the loop omits its name. |
| `inputs` | Show generated values, bounds and source locations. |
| `step` or `s` | Stop at the next system or procedure statement or test checkpoint. |
| `next` or `n` | Advance to the next checkpoint or breakpoint. |
| `continue` or `c` | Resume until a breakpoint, failure or completion. |
| `quit` or `q` | Finish this file without further prompts. |

Debugging requires serial execution. In step mode, `s` follows systems
called by schedules and stops again on repeated loop iterations. Pure
functions run as a unit. Continuing or quitting preserves the test result
and exit status.

A statement stop shows values **before** the statement runs. After a
`let`, step again to see the new binding. At an assertion, `locals`
shows the scope of the check, including on failure with `--debug`.
For example, at the position update in the motion test you can inspect
the same entity through either query binding.

```text
ent> locals
dt  f32  0.5
p  #0  motion.Position x=2
v  #0  motion.Velocity dx=6
ent> current
#0  motion.Position x=2  motion.Velocity dx=6
```

`print` accepts a single name. It does not evaluate expressions.
The inspector shows numbers, booleans, text previews (up to 256 bytes),
entity IDs and direct query components. Enums and indexes show their
numeric values. Other bindings such as buffer views show their type and
`<unavailable>`.

For a property, use `--step --seed 42 --case 2` to focus on one generated
case, or combine `--debug` with `--replay` to inspect a remembered failure.
Use `inputs` before continuing to inspect the original failing values.
Shrinking runs without further prompts.

### Watch mode

```sh
ent test --watch
ent test --watch --filter movements --seed 42 examples/testing
ent test --watch --editor-coverage
```

The first run uses the selected files or directories. After that, the
runner polls for changes and reruns the test files that depend on the
changed inputs. It tracks imported ent-lang modules, declared assets, adjacent
native implementations and their discovered local headers. New test files
are discovered in watched directories. A new ent-lang module can change import
resolution, so adding one reruns the selection. The watcher keeps listening
after failures and syntax errors. Press Ctrl+C to stop.

Each incremental summary describes the files just run. Selection is by
file dependency, including code a previous run did not execute. Property
trials keep the same seed across watch cycles. Requesting coverage reruns
the entire selection to keep totals and editor diagnostics consistent.
Create-only reports (`--report`, `--coverage-report`, `--report-junit`)
and `--list` require a single run. Custom build scripts can read arbitrary
inputs. Restart the watcher after changing inputs it cannot discover.

### Line coverage

```sh
ent test --coverage
ent test --coverage --filter negative
ent test --coverage-report coverage.json --report tests.jsonl
```

The runner counts the starting line of each executable statement in
systems, world initializers, functions and procedures, plus the final
result expression of each function or procedure. A line counts once if
any statement there runs.

Branch coverage counts the true and false outcomes of each `if` statement,
`if let`, conditional expression and conditional spawn or add entry.
The false path counts even without an `else`. Columns distinguish decisions
on the same line. The compiler records the result of the original condition
once. Short-circuit operands and loop iteration counts are outside this metric.
For example, calling `if n < 0 { -n } else { n }` only with positive numbers
covers the line and one of its two outcomes.

The total includes imported ent-lang modules reached by the selected suites
and ordinary helper procedures. It excludes test and property bodies,
generator procedures, schedules, external code and generated test dispatch.
Hits are combined across suites and property trials. Shrinking attempts
do not add coverage. An assertion failure still contributes lines reached
before it failed. A process that exits before recording its result cannot
contribute hits.

`--coverage-report` implies `--coverage` and creates a new JSON file.
It contains `covered` and `total` counts plus a `files` array with absolute
paths, source hashes and sorted one-based `covered` and `missed` line numbers.
The report also gives `branches_covered` and `branches_total`. Each file's
`branches` array lists the line, UTF-8 byte column and whether the `true`
and `false` outcomes ran.
Use a separate path for the test results written by `--report`.

Run `ent test --editor-coverage` from the workspace root to share results
with ent-lsp, or use the coverage commands in Zed and VS Code. The server
shows warnings in open files whose contents still match the saved report.
Results persist in the ent-lang cache until replaced or cleared. Run
`ent test --clear-coverage` from the same directory to remove them.

### Continuous integration

```sh
ent test --seed 42 --min-coverage 85 --min-branch-coverage 75 --report-junit results.xml
ent mutate --min-score 80 --report mutations.jsonl
```

All three thresholds accept percentages from 0 to 100 and compare the
counts before display rounding. The coverage thresholds enable measurement
and apply across the selected suites. A requested metric with no measurable
sites fails the check. Assertion failures and file errors still fail the run.

`--report-junit` writes one XML test case per test or property. Failed
properties include the counterexample and replay information. Suite
compilation errors produce error entries. The XML, coverage JSON and test
JSON Lines reports can be requested together with distinct new paths.
Use a fresh output directory for each CI run.

The mutation score is the percentage of selected mutations killed.
An uncovered mutation counts as a survivor. The default requires all
mutations to be killed. With `--min-score`, survivors are allowed if the
score meets the threshold. A timeout, build error or failing baseline
always fails the run.

### Mutation testing

`ent mutate` checks how well your tests detect small changes in behavior.
For example, consider a function with a minimum score.

```ent
fn qualifies(n: i32) -> bool { n >= 10 }

test "above the minimum" { assert qualifies(11) }
```

Changing `>=` to `>` leaves this test passing. Add
`test "at the minimum" { assert qualifies(10) }` to catch the change.

```sh
ent mutate --list examples/testing
ent mutate --source examples/testing/motion.ent examples/testing
ent mutate --limit 5 --seed 42 --cases 20 examples/testing
```

The runner discovers suites like `ent test` and compiles each suite once
in a temporary directory. It runs the baseline with all mutations disabled
and stops if any test fails. A file that has no tests or does not build is
reported as an `ERROR`, and the other suites are still tested; the command
then fails at the end. Each subsequent test or property trial runs
in a fresh process with exactly one mutation enabled. The executable is
reused only within this command. Your source files stay untouched.

The baseline records which mutation sites each test and each property
trial reaches. For each change, the runner repeats only those cases, in
their original order, stopping at the first failure. A shared module's
sites count once across suites. Property trials retain their seed and
case number (defaults of 42 and 100 cases). The coverage count shows
eligible pairs before early stopping. When no case reaches a site, the
terminal marks it `(uncovered)` and counts it as a survivor.

Coverage assumes repeatable execution. If inputs or control flow depend
on the clock, external state or other sources of nondeterminism, use
`ent mutate --no-coverage` to try every applicable case until a failure.
`--rebuild` also disables coverage filtering. Tests with external effects
repeat those effects on each run.

The compiler swaps `+` and `-`, changes `*` to `+`, flips equality and
inequality, and switches strict and inclusive comparison boundaries.
It also changes supported compound assignments, including ECS accumulations.
Test bodies, property bodies and generator procedures are excluded.
Ordinary helper functions are eligible. Use `--source` to focus on one file.
`--list` shows locations without compiling native executables.

- **KILLED** means a test failed or exited abnormally. The output names
  the first detecting test, including the case and seed for a property.
- **SURVIVED** means all applicable tests passed. Check for missing
  assertions or inputs. Some changes are behaviorally equivalent.
- **TIMEOUT** means a test or property trial exceeded the time limit.
  Use `--timeout 10` to raise the default of five seconds per execution.

Use `ent mutate --report results.jsonl` to create a new report file.
Each completed mutation writes one JSON line with the absolute source path,
one-based line and UTF-8 byte column, original and replacement operators
and outcome. Detected mutations and timeouts include the suite, test title
and property case when applicable. A final `summary` record contains counts,
the number of files left out because of errors (`file_errors`), the number
of available sites before limiting, seed as a decimal string,
case count and timeout. A missing summary indicates an incomplete run.
Existing files are never overwritten.

By default the command fails for survivors, timeouts, an invalid baseline,
build failures or an empty selection. Use `--limit` to reduce the number
of changes compiled and tested. To investigate a discrepancy or a timeout,
run `ent mutate --rebuild` with the same options. This compiles the baseline
and each change separately without runtime selection.

### Assertions and execution

(In a system or a proc: Assertions in a program, above.)

`assert expression` evaluates a boolean expression once. The first false
assertion stops that case and reports its source location. The runner
continues with the next case. A case that executes no assertions fails,
including when a query containing its only assertion visits no entities.
Check the query count explicitly when the number of matches matters.

For a direct comparison of integers, floats or booleans, put the actual
value on the left and the expectation on the right. A failed
`assert score >= 10` reports both values, for example `actual: 7` and
`expected: >= 10`. The compiler reuses the values from the comparison.
Compound boolean conditions keep their usual short-circuit behavior and
report the failing source line.

Use `assert let` to require a field and bind it in the current scope.
The lookup accepts the same sources as a single `if let`, including a
field of an optional binding. A missing entity or component fails the
case at the lookup, even if the expected field value would be zero.

```ent
component Point { x: f32 } capacity 8

test "a spawned point has the requested coordinate" {
  let point = spawn { Point { x: 1.25 } }
  assert let x = Point(point).x
  assert near(x, 1.25, 0.001)
}
```

`assert near(actual, expected, tolerance)` checks that the absolute
difference is at most the tolerance. It compares floating-point values
in double precision. The tolerance must be finite and nonnegative.
NaN and infinite operands fail. A mismatch reports both values, the
difference and the tolerance. A declared function named `near` takes
precedence over the built-in assertion.

A test file has no `main` or `world` of its own. Imported world initializers
run before each test in the usual dependency order. A test file cannot be
imported. Place shared fixtures in ordinary modules. Each selected file is
built once, then each selected case runs in a separate process. Files on
disk and other external resources are still shared.

With no paths, `ent test` looks recursively for `*_test.ent` under the current
directory. Explicit file paths can have other names. Use `--list` to list
cases after parsing or `--list --locations` to include each declaration's
line and column. Select cases with one of `--filter text` (case-insensitive
substring), `--exact name` (case-sensitive full name) or `--literal title`
(the quoted ent-lang source spelling, including escapes, for editor tasks).
Repeat `--literal` to select several tests in one build. The optional
`--report FILE` creates a new JSON Lines file with one result per completed
case, separate from program output. Assertion failures include one-based
line and column numbers. Use `-I dir` to add an import directory. An empty selection
returns a failure status. `--parallel` enables parallel compilation of system
loops within each case. The runner executes cases in sequence.

## Schedules

```
schedule frame(dt: f32) {
  shoot(dt)
  fly(dt)
}
```

Runs systems in order; arguments may be literals, which take the system
parameter's type. Systems must be declared before the schedules that run
them. A schedule can also run a schedule declared before it, its own or
an imported module's: that one's runs take their place, with its
parameters the values given (`schedule frame() { begin()  ui()
present() }`, where `ui` is a module's schedule of the steps it needs).

```
schedule frame(dt: f32) run_if !Paused {
  setup() run_if Clock.frame == 0
  move(dt)
}
```

`run_if cond` makes a run, or the whole schedule, conditional. The condition
is a bool over uniques and the schedule's parameters, evaluated when the run
(or the schedule) would start; its reads count as the run's when the
scheduler forms stages, and a conditional run is never fused with others.

## Systems on the GPU

```
gpu system integrate(dt: f32) {
  for p: mut Position, v: Velocity {
    p.x += v.dx * dt
    p.y += v.dy * dt
  }
}
```

A `gpu system` runs its `for`s on the GPU where the program is built for
one (`tools/ent build --gpu`: an NVIDIA GPU, with its driver), and on
the CPU where it is not, with the same results. It is a
contract like `reads` and `writes`: the compiler checks it either way,
and says what in a `for` keeps it from the GPU. The system's code around
its `for`s runs on the CPU.

A `for` of a `gpu system` may read and write the components of the
entity it visits, its id and whether it has a component (filters,
`has`, `where`, `optional`), give it or take a component kept in place
(not `apart`), and read uniques, consts and buffers and call the
program's own fns, which do the same, look up other entities' fields,
go along a relation's edges (not a tree's) from either end, reading and
writing the edges' fields and the other end's, and send whole numbers to
other entities or accumulate them into uniques
(`+=`, `-=`, `min=`, `max=`: the same in any order, so combined as they
are sent), from the body or from loops in it, and keep running sums
(`let first = Laying.stubs += s.meets`), and give a buffer rows
(`Marks += { .. }`), which lie in the order of the entities as on the
CPU. Not yet: sending fractions or with `=`, a `for` over other entities
inside it that no index answers, extern fns and texts (a table's
numbers are fine), and of trees more than a parent and one level in
order (`top down`, `bottom up` where nobody is a parent and a child,
whole numbers combined). Later, or never: `connect`, `disconnect`, `on` (reactive), `by` (but in a
`for` that only reads and gives rows to buffers), spawning,
destroying and `apart` components, procs, writing a component a reactive
query reacts to. Around its `for`s the system reads and writes uniques;
what it does to entities or buffers goes in a system of its own.
`docs/gpu.md` has the design and what comes when.

## Programs on many ranks

```
component Colony { number: i32, food: i64 }
component Bee { home: entity, energy: i32 }
distribute Colony by number
distribute Bee by home
```

A program built with `tools/ent build --ranks N` runs as several
processes started by MPI, on one machine or several, and says what it
says on one. `distribute
Component by field`, a top-level declaration, splits the entities that
have the component over the ranks: by ranges of a whole number, or each
with the entity its field names. The setup, before `main`'s first
`loop`, every rank runs whole; from there a `for` over them goes through
each rank's own, adds up what they add into uniques, and reads and sends
to entities of other ranks; devices are rank 0's. What else is allowed,
and what not yet, is in `docs/ranks.md`. Without `--ranks` the
declaration changes nothing.

## Extern systems

```
extern system report(scale: f32) reads Position, Clock writes Console
```

A system without a body, implemented in C as `void ent_report(ent_world
*world, float scale)` against the generated header, which declares it. It
gets the whole world, and the compiler cannot check that it keeps to what
it declares: where values are enough, an extern fn or proc is the safer
way out.
Schedules run it like any system. Since the compiler cannot see what it
does, what it declares is its access: every field of the components,
uniques and relations it names; an archetype in `writes` means it spawns
entities there. Without `reads` or `writes` it is ordered against every
other system. Output and other effects outside the world are not part of
the contract: extern systems that must stay in order because of them write
a common unique (`writes Console`), or declare nothing.

## Fns

```
fn square(x: f32) -> f32 { x * x }

fn distance(ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
  let dx = ax - bx
  let dy = ay - by
  square(dx) + square(dy)
}

fn wall(maze: text[868], col: i32, row: i32) -> bool {
  maze[row * 28 + col] == '#'
}

system chase() {
  for g: mut Ghost where !wall(Maze, g.col + 1, g.row) {
    g.far = distance(g.x, g.y, Player.x, Player.y)
  }
}
```

A `fn` computes a value from its parameters. Its body is statements and
then the value it gives, which has the type after `->`:

```
fn pellets(maze: text[868]) -> i32 {
  var n = 0
  for i in 0..len(maze) {
    if maze[i] == '.' { n += 1 }
  }
  n
}

fn clamp(x: i32, low: i32, high: i32) -> i32 {
  var y = x
  if y < low { y = low } else if y > high { y = high }
  y
}
```

- The statements are those that compute: `let`, `var` and assignments to
  vars, `if` with `else if` and `else`, and counted `for`s, nested as in a
  system.
- The last thing in the body is the value. An `if` that starts it is a
  value (and so has an `else`): after its last branch comes the body's
  `}`, or what continues a value (`if a { 1 } else { 2 } + x`, `... as
  f32`). Any other `if` is a statement. A `-` after an `if` starts the
  next thing; to subtract from an `if`, write it in parentheses.

- It never sees the world: no uniques, no components, no `for` over
  entities, no `spawn`, no procs. What it needs of them a system passes in, so what a system reads
  and writes is still what its own body says. A text is passed like any
  value, whole.
- A call is computing like arithmetic: the same result for the same
  arguments and nothing else. It may run on several threads at once, be
  moved, or be dropped if its value is not used, and it does not keep a
  `for` from running on all cores.
- Parameters and the result are of any type; a literal argument takes the
  parameter's type, a text its capacity (widened or cut).
- A fn may give several values: `-> (i32, i32)`, with `(col, row)` as what
  it gives, see Several values below.
- A fn is declared before it is called. It may call other fns, also
  `extern` ones, and itself: `fn gcd(a: i64, b: i64) -> i64 { if b == 0
  { a } else { gcd(b, a % b) } }`. Nothing bounds how deep.
- Fns are called in systems, `world` and other fns, not in `main` or a
  `run_if` condition.
- A module's fns are visible to the files that import it, like its other
  declarations. C does not hear of them: they are in no header.

A `proc` acts: it is called for what it does, by the procs it calls in
turn (a device's, in the end: `rect`, `put`), and may give a value too.

```
proc mark(x: f32, y: f32, w: f32, h: f32, colour: i32) {
  rect(x, y, w, h, colour)
  if w > 40.0 { label("wide", x + 2.0, y + 2.0, 12.0, 0xffffff) }
}
proc both(n: i32) -> i32 {
  put("number {n}")
  n + 1
}
```

- Its body is statements; one that gives a value ends with it, as a fn
  does.
- Like a fn it has nothing of the world: no uniques, no entities. What
  it needs it is given.
- A proc is called where an `extern proc` is: in systems, `world` and
  other procs; not in a fn, which only computes.

### Said first, with the body later

```
proc odd(n: i32) -> bool

proc even(n: i32) -> bool {
  var is = true
  if n != 0 { is = odd(n - 1) }
  is
}

proc odd(n: i32) -> bool {
  var is = false
  if n != 0 { is = even(n - 1) }
  is
}
```

A fn or proc is called by what is declared after it. Two that call each
other cannot both come first, so one is said without its body, and what
stands between it and its body may call it. The body follows further
down in the same file, once, with the same parameters and result; a fn
or proc that is said and never given one is an error. (`extern` is
another thing: that one's body is in C.)

### A var's text to add to

```
import text

proc tree(out: mut text, depth: i32) {
  out += "("
  if depth > 0 {
    tree(out, depth - 1)
    out += " "
    tree(out, depth - 1)
  }
  out += ")"
}

system show() {
  var all = ""
  tree(all, 3)
  put(all)
}
```

A fn or proc may be given a var's text (one of any length) to add to,
`out: mut text`. In its body the parameter is a var; what it holds at
the end, the var it was given holds after the call. So a text made by
many calls, a recursion that writes JSON or a tree, is one text that
grows where it is (see Text of any length), not a text each call makes
and its caller copies into its own.

- The argument is a `var` of text, by its name, and not one from outside
  a `for` over entities. One var is given to one such parameter of a
  call.
- What was read of the var before the call stays as it was, and so does
  a text the fn also gives as its value: where something may still have
  the text, the call is given a copy.
- Not to C (`extern`), and not through a value of a fn or proc.

### Fns and procs as values

A fn or a proc is a value where a type says what it takes and gives:

```
component Custom { draw: proc(x: f32, y: f32, w: f32, h: f32), data: i32 }
component Transition { seconds: f32, ease: fn(t: f32) -> f32 }

fn ease_out(t: f32) -> f32 { 1.0 - (1.0 - t) * (1.0 - t) }
proc dial(x: f32, y: f32, w: f32, h: f32) { circle(x, y, w, 0x3a7bd5) }

world {
  spawn { Custom { draw: dial, data: 0 },
          Transition { seconds: 0.5, ease: ease_out } }
}
system draw() {
  for b: Box, c: Custom, tr: Transition {
    let paint = c.draw
    let ease = tr.ease
    paint(b.x, b.y, b.w * ease(0.5), b.h)
  }
}
```

- `fn(T, ...) -> U` and `proc(T, ...)` (also `proc(T) -> U`) are types,
  of a field, a parameter or a unique. A parameter may be named in them,
  for the reader. What such a fn gives is a number, a bool, an enum or a
  text.
- The name of a fn or proc is a value where one of its shape is
  expected: its own, an imported module's or an `extern` one. It takes
  and gives exactly what the type says.
- What holds one is called like a function: a name (`let paint =
  c.draw`, a parameter, then `paint(...)`) or the field itself
  (`c.draw(b.x, b.y, b.w, b.h)`, `tr.ease(0.5)`). A proc that is held is
  called where procs are, and not in a fn.
- Two are compared with `==` and `!=` (`if tr.ease == linear`).
- The program is closed: the compiler knows every fn and proc that is
  used as a value anywhere. A value is the number of its function among
  those of its shape, a byte, and a call through it asks which one it is
  and calls that one: no pointers, and the call can be inlined. In the C
  header such a field is an enum of those functions
  (`ent_fn_of_f32_to_f32_ease_out`).
- `none` is no function, where one is expected (`Custom { draw: none
  }`, `if c.draw != none`): calling it does nothing, and gives 0 (no
  text). It is the 0 that memory that was never set holds.

### Several values

```
fn step(col: i32, row: i32, way: Way) -> (i32, i32) {
  (col + dx(way), row + dy(way))
}

fn target(kind: Kind, scatter: bool, pcol: i32, prow: i32) -> (i32, i32) {
  if scatter { (26, 0) }
  else if kind == Kind.Pink { step(pcol, prow, Way.Up) }
  else { (pcol, prow) }
}

system chase() {
  for g: mut Ghost {
    let (tcol, trow) = target(g.kind, Phase.scatter, Pac.col, Pac.row)
    var (col, row) = step(g.col, g.row, g.dir)
    ...
  }
}
```

A fn gives several values by naming their types in parentheses after
`->`. What it gives is then `(a, b)`, a call of a fn that gives the same,
or an `if` whose branches each give them. `let (a, b) = ...` takes them
apart into locals, `var (a, b) = ...` into vars; the right side is again a
call, `(a, b)` or such an `if`.

There are no tuples besides: several values are not a value. They cannot
be a field, a parameter or a local, and a call that gives several cannot
stand where one value is expected. An `extern fn` gives one value, as C
does.

## Consts

```
const FRACBITS = 16
const FRACUNIT = 1 << FRACBITS
const ANG45: u32 = 0x20000000
const ANG1 = ANG45 / 45
const SOLID = 0x02

fn whole(x: i32) -> i32 { x >> FRACBITS }
for t: mut Thing where t.flags & SOLID != 0 { t.angle += ANG45 }
```

A const is a value by a name: a number or a bool that is the program's
own and never changes.

- Its value is written out: numbers and bools as they are, other consts
  declared before it, and what computes with them (`+`, `<<`, `|`, `!`,
  `as` a number's type).
- It has the type after its name (`const ANG45: u32 = ...`, which its
  value is written in), or else the one its value has: that of a const
  in it, an `i32` for whole numbers and an `f32` where a float is among
  them. It is of that type wherever it is used, like a value a `let`
  names.
- It is declared at the top level, before what uses it, and belongs to
  its module like a fn (`limits::FRACBITS`). A local of its name comes
  before it.
- It is used where a value is computed: in systems, `world`, fns and
  procs, and other consts.

Not yet: a const where a number is written as it is, which is a
capacity (`capacity N`, `text[N]`) and a value of a table's row.

## Tables

```
table road { x: f32, y: f32 } = [
  { x: -1.0, y: 2.0 }, { x: 4.0, y: 2.0 }, { x: 4.0, y: 8.0 }
]
table primes: i32 = [2, 3, 5, 7, 11]

let tx = road[w.leg + 1].x
for i in 0..len(primes) { sum += primes[i] }
```

A table is a list of rows that is the program's own and never changes:
with named fields, each row giving a value for every one of them, or of
one type (a plain list).

- `name[i].field` and `name[i]` read a row, in systems and in fns (a
  table is not of the world); where there is no row `i` they give nought
  (`false`, the first case of an enum, an empty text), as a text's byte
  past its end does. `len(name)` is the number of rows, an `i32`.
- `let point = name[i]` gives a row a name, and `point.field` reads it;
  `for point in name { }` goes over the rows in their order, and `for i,
  point in name { }` gives each one's number too (its case, for a table
  with a row for each case). Such a name is read by its fields, and
  never assigned. A row of a plain list is its value (`for number in odd
  { all += number }`).
- A field is a number, a bool, an enum (`kind: Kind.Frost`), a
  `text[N]` or a `text` of any length; a value is written as it is: a
  literal, with `-` before a number.
- A row is `{ field: value, ... }` with every field, in any order.
- It is declared at the top level, before what reads it, and belongs to
  its module like a fn.

A table may have a row for each case of an enum instead of rows that are
counted:

```
enum Kind { Arrow, Cannon, Frost }
table towers[Kind] { cost: i32, reach: f32 } = [
  Arrow:  { cost: 40, reach: 3.2 },
  Cannon: { cost: 70, reach: 2.6 },
  Frost:  { cost: 60, reach: 2.2 }
]
table short[Kind]: i8 = [ Arrow: 'a', Cannon: 'c', Frost: 'f' ]

let c = towers[t.kind].cost
for kind in Kind { all += towers[kind].cost }
```

- Each row is named by its case, in any order, and every case has one,
  once: an enum that gets another case does not compile until its
  tables have a row for it.
- It is read by a value of that enum (`towers[kind]`), not by a number,
  and a table of counted rows not by an enum: no cast, and no row that
  is not there.
- `for name in Enum { ... }` runs its statements for every case of an
  enum, in their order; `name` is the case.

A table is a value where a type says what its rows are:

```
table road_a { x: f32, y: f32 } = [ ... ]
table road_b { x: f32, y: f32 } = [ ... ]
component Level { road: rows { x: f32, y: f32 }, costs: rows[Kind] i32 }

fn road(level: i32) -> rows { x: f32, y: f32 } {
  if level == 0 { road_a } else { road_b }
}
let tx = road(Game.level)[w.leg + 1].x
for i in 0..len(l.road) { ... l.road[i].y ... }
```

- `rows { field: type, ... }` is the type of the tables with such rows,
  `rows type` that of the plain lists of a type, and `rows[Enum] ...`
  that of those with a row for each case. A field, a unique, a parameter
  and a fn's result may have it.
- A table's name is such a value where one of its shape is expected;
  `none` is the table without rows (`len` 0, every read nought).
- What holds one is read like the table: `value[i].field`, `value[i]`,
  `len(value)`, `let row = value[i]`, `for row in value { }`.
- The program is closed, so the value is the number of the table among
  those of its shape that are used as values. The rows of those are also
  kept in one table, one's after another's, and a read through a value
  reads there, from where its table starts: as fast with many such
  tables as with one.

A row is a value where a type says what its fields are:

```
component Walker { at: row { x: f32, y: f32 }, way: rows { x: f32, y: f32 } }

fn last(way: rows { x: f32, y: f32 }) -> row { x: f32, y: f32 } {
  way[len(way) - 1]
}
fn apart(a: row { x: f32, y: f32 }, b: row { x: f32, y: f32 }) -> f32 { ... }

w.at = w.way[w.leg]
if w.at == last(w.way) { ... }
let far = apart(w.at, road_a[0]) + w.at.x
```

- `row { field: type, ... }` is the type of the rows with such fields,
  of whichever table (one with counted rows, or one with a row for each
  case). A field, a unique, a parameter and a fn's result may have it.
- `row of road` is the same type said by a table that has such rows,
  and `rows of road` the type of the tables with rows as that one's
  (and a row for each case of the same enum, if it has that): no fields
  to write out again. The table is declared before.
- `table[i]`, `value[i]` of the table a value holds, a name that stands
  for a row (`let point = road[i]`) and `none` are such values where one
  is expected. A row the table has not is `none`.
- What holds one is read by its fields: `w.at.x`, `last(way).y`,
  `Home.x` for a unique that is a row. `none` reads as nought.
- Two are compared with `==` and `!=`: the same row of the same table.
- A value is 32 bits: the row's number among all the rows of the tables
  that such rows are taken of anywhere in the program, which are also
  kept in one table. Reading a field is one read of that, whichever
  table the row is of.

## Buffers

```
buffer Shapes { x: f32, y: f32, w: f32, h: f32, color: i32, round: bool } capacity 4096
extern proc draw_shapes(them: Shapes)

system draw() {
  Shapes = []
  Shapes += { x: 0.0, y: 0.0, w: 800.0, h: 2.0, color: 0x202020, round: false }
  for p: Position, b: Ball where p.x > 0.0 {
    Shapes += { x: p.x - b.r, y: p.y - b.r, w: b.r * 2.0, h: b.r * 2.0,
                color: b.hue, round: true }
  }
  draw_shapes(Shapes)
}
```

A buffer is a list of rows that the program fills: where many things go
to a device at once (all there is to draw), in place of a call for each.

- `buffer Name { field: type, ... } capacity N`, at the top level. A
  field is a number, a bool, an enum or an entity. It holds at most `N`
  rows; a row
  more stops the program, which says so (as every check the compiler
  makes, a spawn past an archetype's capacity too: after what the
  program wrote, `ent: ` and why on stderr, and exit status 3).
  `capacity Name N` gives a
  buffer that was declared before, a module's too, another capacity.
- `Name += { field: value, ... }` gives it a row after those it has:
  every field, in any order. Outside a `for` the row is there at once.
  In a `for` over entities it is there when the `for` ends, with those of
  the entities before it before it: the rows lie in the order of the
  `for`'s entities, however it ran. An entity gives one row for each `+=`
  the `for` has (under an `if`, or none), not in a loop inside it.
  Such a `for` only computes: `--parallel` runs it on all the cores.
- `Name = []` empties it, outside a `for`. `Name = [{ field: value, .. };
  n]` gives it `n` rows, all alike, in place of those it had (none where
  `n` is below nought; more than it holds stops the program); `Name +=
  [{ field: value, .. }; n]` gives it them after those it has.
  `Name = Name[..n]` keeps its first `n` rows as they are, and none after
  them: all it has where it has no more, none where `n` is below nought.
  Rows given after that come after those, as after `Name = []`. There
  are no slices besides.
- `Name = Other` gives it the rows of buffer `Other`, in their order, in
  place of those it had: a buffer of the same fields, of the same types,
  in the same order. More than it holds stops the program. Outside a
  `for` (or in one that takes turns).
- `Name[i].field = value` gives a row it has another value in a field,
  and so `+=`, `|=` and the other assignments; where it has no row `i`,
  nothing happens. Outside a `for` over entities, or in one whose
  entities take turns (`in turn by`), where a buffer is changed and read
  as outside one.
- In a `for` over entities, `Name[i].field = value` (with `=`) gives the
  row its value where it stands, also from a loop of the body. Each
  entity writes rows of its own, which is what the compiler sees in the
  row: a place the same for every entity (consts, uniques, what is read
  of other buffers, and sums of them), plus what a running sum gave the
  entity, plus at most an offset inside that sum's interval, the rows
  from what it gave up to that plus the value the entity added:

  ```
  let row = Laying.rows += 1              // one row each: [row, row + 1)
  Order[Pairing.order + row].who = e
  let slot = Laying.slots += many         // `many` rows each
  for k in 0..many { Index[Pairing.index + slot + k].row = row }
  ```

  The intervals of the entities do not overlap where no value added is
  below nought, so no two write one row, and what the buffer holds after
  does not depend on the order they ran in. Any other row is an error.
  What is not seen where the program is compiled is asked where it runs,
  for no more than a comparison: a value added that may be below nought,
  an offset other than `k` of `for k in 0..` the value added, or none
  where that may be nought. Where it does not hold the row is not
  written, and the program stops after the `for`, on one core, on many
  and on the GPU alike. All writes of one buffer in a `for` are by one
  running sum, from one place. The `for` reads nothing else of the
  buffer (its `len` it may) and gives it no rows. A row number (`index
  of Name`) past the buffer's room is outside too. Not yet in a `for`
  inside a `for`, nor in one that goes along a tree, by a field or
  reacts to changes.
- A `for` over entities may give each entity a **window** of a buffer:
  rows of its own that it reads and writes as it likes, its rows from
  the row before, `+=` too. It is a binding like a component's, the
  buffer's name and where the rows start and how many there are, of
  what the entity has:

  ```
  for c: Colony, w: mut Cohorts[c.cohorts, Colonies.rows] {
    for i in 0..len(w) {
      let here = w[i].bees
      if here > 0 { w[i].bees = here - died(c, i) }
    }
  }
  ```

  `w[i].field` is row `start + i` of the buffer, `len(w)` how many rows
  the window has. With `mut` the entity takes the rows when its body
  starts: each says which entity of this run of the `for` took it, and
  where another took it too, or the rows are not all rows the buffer
  has, the program stops after the `for`; so does a row `i` outside the
  window (which reads nought and is not written). So the entities have
  rows apart and what the buffer holds after does not depend on the
  order they ran in, on one core, on many and on the GPU alike. Without
  `mut` the rows are only read and nothing is taken (as a buffer in a
  `for` is read anyway). A `for` with a window of a buffer does nothing
  else to it but read its `len` and read rows by the buffer's name
  (`Cohorts[k].bees`); where it reads so, the windows of all its
  entities are taken first, by a pass of their own before the `for`
  (reading what says where they are), each row copied as it is taken,
  and a row read by the name that one of them took, the entity's own
  too, is read from that copy. So what is read by the name is as it was
  before the `for`, wherever it is: neighbours' rows for a smoothing, as
  a copy of the buffer made first would give, or the rows of earlier
  levels of a tree while each sink writes its own lists after them
  (`bench/treecode/groups.ent`). The copy costs a write of each field so
  read for each row taken, and as much room as the buffer's fields read
  so. One window of a buffer each, of the visited entity's own bindings
  (not in a pattern, nor in a `for` that takes turns, where the buffer is
  read and written as it is, nor in a `for` inside a `for`, which reads
  its entities). In a `for` that goes along a tree, by a field or reacts
  to changes each entity takes its window where it gets to it, and the
  buffer is used through the windows only. Taking is a write for each
  row of each window every run, about what reading them costs.
- A fn or proc of the program may take **rows** of a buffer, a window or
  all the buffer has, as a window of its own: `cohorts: Cohorts[]` to
  read, `cohorts: mut Cohorts[]` (a proc's) to change too. It reads and
  writes them by their number from 0 (`cohorts[i].bees`, `len(cohorts)`),
  and gives no rows and takes none. It is given a window by its name
  (`shift(w, Stage.Eggs, 0)`, a `mut` one where it changes them), or the
  buffer by its name, all its rows (in a `for` only to read), and hands
  them on as it was given them. A row outside them reads nought and is
  not written; given a window of a `for`, the program stops after it, as
  there. A proc that changes nothing else (it is given rows and values,
  and calls only fns and such procs) leaves the entities of the `for` it
  is called in apart, on many cores and on the GPU. So the same helpers
  serve one colony that has the buffer to itself and many that each
  have a window of it.
- `len(Name)` is how many rows it has and `Name[i].field` a row's field
  (nought where it has no row `i`); in a `for` that gives it rows, as it
  was before the `for`.
- An `extern proc` may have a buffer for a parameter (`them: Shapes`),
  and is handed it by its name, outside a `for`. In C the parameter is
  how many rows there are (an `int32_t`) and then, for each field, where
  its values are, one for each row (`const float *`, `const int32_t *`,
  `const bool *`; an enum's are its bytes): `void ent_draw_shapes(int32_t
  count, const float *x, const float *y, ..., const bool *round)`. The
  values of a field lie one after another, so a device can pass them on
  as they are (to a graphics card, say). The proc reads them while it
  runs and keeps nothing: the buffer is the program's, and may be
  emptied or filled anew after.
- A buffer is not of an entity and no `for` goes over it; it is of the
  world like a unique, and systems that fill or read it keep their order
  as with one.

A fn or proc has nothing of the world, and so no buffer but one it is
given:

```
buffer Bytes { value: u8 } capacity 4096
buffer Screen { pixel: u8 } capacity 64000

fn short_at(bytes: Bytes, at: i32) -> i32 {
  bytes[at].value as i32 | (bytes[at + 1].value as i32) << 8
}
proc plot(screen: mut Screen, x: i32, y: i32, shade: u8) {
  screen[y * 320 + x].pixel = shade
}
extern proc read_file(name: text[126], into: mut Bytes)

system load() {
  read_file("doom1.wad", Bytes)
  let lumps = short_at(Bytes, 4)
  plot(Screen, 10, 20, 255)
}
```

- A parameter's type may be a buffer, by its name: the fn or proc is
  given that buffer, by its name too (`short_at(Bytes, 4)`), and reads it
  under the parameter's name as a system does: `bytes[i].field`,
  `len(bytes)`. It may pass it on to another.
- A fn only reads it. It is still computing, of the rows the buffer has:
  a `for` over entities may call it for each of them, and runs on all
  the cores if it could without.
- A proc may be given one `mut`, and changes it as a system does: a
  row's field, a row more (`screen += { .. }`), none (`screen = []`), so
  many alike, its first rows (`screen = screen[..n]`). It is given it outside a `for` over entities, and the
  system that gives it writes the buffer. What was given `mut` may be
  passed on to read; what was given to read is not passed on `mut`.
- An `extern proc` that is handed a buffer `mut` fills or changes it. In
  C the parameter is where the number of its rows is (an `int32_t *`:
  how many there are, and for the proc to say how many it left), how
  many rows it holds at most (an `int32_t`), and where each field's
  values are, not `const`: `void ent_read_file(const ent_text126 *name,
  int32_t *count, int32_t capacity, uint8_t *value)`. A count it leaves
  below nought is nought, and one above what the buffer holds is that.

### Row numbers

```
buffer Arena { w: i32 } capacity 268435456
buffer Watch { clause: index of Arena, blocker: i32 } capacity 134217728
unique Search { conflict: index of Arena }

fn size(arena: Arena, c: index of Arena) -> i32 { arena[c].w }

system scan() {
  var c: index of Arena = 0
  while c < len(Arena) {
    Search.conflict = c
    c += 2 + size(Arena, c)
  }
  Search.conflict = none
}
```

`index of Name` is the type of a row number of the buffer `Name`, which
is declared before: a value of its own, which reads and writes the rows
of that buffer and of no other.

- `Name[c].field` and `Name[c].field = value`, where `c` is one, read and
  write the row without asking whether the buffer has it: the row in the
  buffer's room. Past the rows it has, a row reads as it was left (a row
  that `Name = Name[..n]` or `Name = []` let go, or one never written),
  and not nought; a write there is kept for the row that is given there
  next. Where it is no row of the room at all (below nought, or past
  it), it is one of the room's rows all the same. A number that is not a
  row number reads and writes as before, nought where there is no row.
  (Reading past the end so is allowed for now; it may become an error
  later.)
- A row number with an `i32` is a row number of the same buffer: `c +
  2`, `c - 1`, `l ^ 1`, `-c`, `~c`, `c += k`. Two of the same buffer are
  taken one from the other (`b - a`), which is how many rows apart they
  are, an `i32`; nothing else is computed with two.
- It is compared with one of the same buffer and with an `i32`: `c <
  len(Arena)`, `c == none`.
- A number written out is one where a row number is expected (`var c:
  index of Arena = 0`), and `none` is -1, no row.
- `as` makes it an `i32` (or another whole number) and makes a whole
  number one, also one of another buffer: `c as i32`, `n as index of
  Arena`, `(l >> 1) as index of Vars`.
- A field of a buffer, a component or a unique may hold one, and a fn or
  proc be given one and give one back; not an edge, and not C (an
  `i32`).
- It is stored in as few bits as its buffer's room needs (8 up to 128
  rows, 16 up to 32,768, else 32), and a buffer that is read by row
  numbers has room for a power of two of rows, at least its capacity:
  the room is what the number is masked to, and is reserved, not used,
  until it is written.

### Indexes

```
component Car { lane: i32, key: i64 } capacity 100000
component Spot { x: f32 } capacity 100000
component Speed { v: f32 } capacity 100000

index Traffic of Car by key { x: Spot.x, v: Speed.v }

fn after(rows: Traffic, row: index of Traffic) -> f32 { rows[row + 1].x }

system follow() {
  for me, c: Car, at: Spot {
    let r = Traffic.row(me)                  // where it is in the order
    let first = Traffic.find(c.key >> 32 << 32)   // its lane's first row
    if r + 1 < len(Traffic) { ... Traffic[r + 1].who ... after(Traffic, r) }
  }
}
```

An index is the entities that have its components in the order of a
number of the first one's (its key: a whole number or a fraction; of a
partition an enum, a bool or a u8, see Partitions), as the rows of a buffer that
the program keeps and the systems only read: `examples/traffic/lanes.ent`
finds the car ahead and the cars beside each car so.

- `index Name of Component, .. by field`, at the top level, after the
  components. Each row has the entity's key (`key`) and the entity
  (`who`), and, after `{ }`, a field of the entity's components under a
  name of its own (`x: Spot.x`). The entities it holds are those that
  have every component named, in it or in `{ }`; with the same key, in
  the order the program keeps them in, however it was made (as a `for
  ... by` visits them). Each row also has that place (`place`).
- It is read as a buffer is: `Name[r].field`, `len(Name)`, and handed by
  its name to a fn or proc (`rows: Name`), which reads it. Nothing gives
  it rows, takes them, or changes them.
- `Name.row(e)` is where entity `e` is in it, an `index of Name`; `none`
  where `e` is not there. `Name.find(key)` is the first row whose key is
  not below `key` (as many as it has, where none is), by halving the
  rows; a fn or proc that was given the index asks `rows.find(key)`.
- It is up to date when a system starts: made again before the first
  system that reads it after one that changed what it holds (the key,
  the fields it copies, or which entities have its components), and
  only then: a system that could have changed it but did not, as a `for`
  whose `where` held for nobody, has nothing made again. A system reads
  it as it was when the system started, also where it changes what it
  holds itself.
- It is made again one of two ways. Where it holds the same entities as
  before (only keys and copied fields changed), each entity writes its
  key and fields into its own row (a `for` that runs on all cores from
  16,384 entities on, built with `--parallel`),
  and the rows that are out of order then go down past those above them
  one by one (by key, then by place): about a pass over the rows where
  few moved in the order, and where that would move them more steps than
  there are rows (keys that changed much), it stops and the index is
  made anew as below. Of a grid, where more than one row in 64 is
  below the one before, the entities are put in order instead by their
  cell, as a `for ... by` does, on many threads: the same order. (`ent build --tune` with a trace may choose another than
  64; see tools/ent.)
  Where entities came, went, or got or lost a component of it, it is
  made anew: every entity in order by its key (as a `for ... by` does)
  and each told its row. With 120,000 cars of which few overtake or
  change lanes in a step (`bench/traffic`), 0.21 ms the one way and 1.24
  the other, on one core.
- After the key, or after `{ }`: when it is brought up to date, `lazy`
  (the default: before the first system that reads it after one that
  changed it) or `eager` (right after each system that changed it); and
  how, `rebuild` (every entity sorted anew each time) or `incremental`
  (only the entities whose key, or a field it copies, changed, found by a
  reactive `for` and each row moved up or down to its place; anew where
  entities came or went, or where rows would move more steps than there
  are rows), or neither said (as fits, below). `index Traffic of Car by
  key { x: Spot.x } eager incremental`. A grid is not `incremental` (its
  cells are worked out for every entity each time).
- `clustered` after the key (`index Order of Car by key clustered`, or
  after a grid's `cell` and `wrap`) keeps the archetype's rows themselves
  in the index's order: the entity of the index's row r is at row r,
  whenever a system starts (the index is made before every system where
  it is out of date, and the rows move into its order then: every column,
  the entity table following). A plain `for` over them goes in that
  order, and a `for ... by` the key finds them in it (no sort). The
  entities it holds are of one archetype, which no sorted tree keeps, and
  an archetype has one clustered index at most.
- Each entity keeps where its row is in the first component, in a field
  of the index's (`row_in_Name`), and its place among the entities as
  they are stored (`place_in_Name`), which a spawn does not give; the C
  header shows them. The rows are not part of a saved world: they are
  made again from the entities.
- The index declares for itself, in its module, the system that makes it
  (`Name_update`), those that say it is out of date (`Name_stale`,
  `Name_moved`), the uniques that say it is up to date and holds the
  same entities (`Name_fresh`, `Name_whole`), the procs that tell the
  entities their rows and put them in order again (`Name_number`,
  `Name_settle`), the fn that halves its rows (`Name_find`) and, of a
  grid, those that count the rows out of order and say whether they are
  many (`Name_below`, `Name_tangled`); those names are taken.
- Its rows are as many as its first component's capacity at most.

#### Hash indexes

```
component Ship { number: i64, team: i32, name: text } capacity 4096

index ByNumber of Ship by number hash unique
index ByTeam of Ship by team hash
index ByName of Ship by name hash incremental

system look(t: i32) {
  let s = ByNumber.get(49)                  // the entity, or none
  if let n = Ship(ByName.get("ada")).team { ... }
  for x: Ship where x.team == t { ... }     // the ships ByTeam has of t
}
```

`by key hash` after the components makes an index that finds the
entities of a key, by a hash of it, in place of an order.

- The key: a whole number, an enum, an entity or a text. A text is held
  by two hashes of it (of 64 bits each, by two seeds; texts are taken
  for one where both are the same, a chance of 2^-128).
- `Name.get(key)` is the entity that has the key, the first as they are
  stored where several have it, and `none` where none has it; in a
  system.
- A `for` whose `where` asks `x.key == value` (or `value == x.key`, or
  that among the conditions `&&` joins), of a binding of the index's
  component, visits only the entities the index says have the value,
  where it can: the value the same for all of them (literals, consts,
  cases of enums, locals not declared `var`), the index holding the
  same entities as the `for`, and nothing in the system before the
  `for`, nor in it of other entities, changing the key or which
  entities there are (spawns, despawns, moves, procs called). It visits
  them in the order they are stored, and asks the `where` still: the
  same as without the index. Where one in 64 of the entities or more
  have the value, it looks at all of them as without the index (which
  costs less there), decided as it runs.
- `unique` after `hash` (on the same line): where two entities have one
  key when the index is made again, the program stops (exit status 3),
  naming the key and both entities.
- Kept as the others, `lazy` or `eager`, and `rebuild`, `incremental`
  or as fits (neither said). It has no order: as fits and `incremental`
  are the same, kept up by what changed alone: a reactive `for` goes
  through the log of the entities that came or whose key or copied
  fields changed (on one thread), and each gets a row at the end of its
  key's list (where its key is the same, its copies are written into
  its row). The row of one that went, lost a component or has another
  row now stays, and `get` and the `for`s the index answers pass over
  it. Made anew where its rows come to twice as many as when it was
  made last, or to its room, or where keys come to more than half its
  slots; `rebuild` makes it anew every time.
- Its slots (`Name`, a power of two, twice the keys at least and as
  many as twice the first component's capacity) hold the keys, and its
  rows (`Name_list`, as many as the slots: a row for each entity as
  made, one more for each that came or changed its key since) the
  entities: `who`, the key, `place`, the rows before and after of its
  key, and what `{ }` copies; its tags (`Name_tags`, a byte for each
  slot) let a key be looked for 16 slots at a time. The names
  `Name_list`, `Name_tags`, `Name_changed`, `Name_keys`, `Name_built`,
  `Name_home`, `Name_tag`, `Name_mark`, `Name_slot`, `Name_append`,
  `Name_build` and `Name_join` are taken
  besides those above. Not `find`, `[r]` or `for ... by`: it
  has no order.
- `hash_of(x)` and `hash_of(x, seed)`, built in: the hash it takes, of a
  whole number, an enum, an entity or a text, as a `u64` (rapidhash's
  mix: one 64 by 64 bit multiply, the halves of the product xored).

#### Partitions

```
enum Stage { Susceptible, Exposed, Ill, Recovered }
component Person { stage: Stage, age: i32 } capacity 100000

index Stages of Person by stage partition

system day() {
  let ill = Stages.count(Stage.Ill)          // how many are ill
  for v in Stages.parts { put("{v}: {Stages.count(v)}") }
  for p: mut Person where p.stage == Stage.Ill { ... }
  for p: Person where p.stage == Stage.Exposed || p.stage == Stage.Ill { ... }
  for p: Person where p.stage != Stage.Recovered && p.age > 60 { ... }
}
```

`by field partition` after the components makes an index of a field of
few values: an enum, a bool or a u8 (256 values at most).

- `Name.count(value)` is how many entities have the value (an i32), in a
  system.
- `for v in Name.parts { }` goes over the values that some entity has,
  smallest first (an enum's in its cases' order, false before true), in
  a system.
- A `for` whose `where` asks for values of the field, the same for all
  its entities (as of a hash index: literals, consts, cases, locals not
  `var`), visits only the entities that have them: `x.f == a`, any of
  some (`x.f == a || x.f == b`), or none of some (`x.f != a && x.f !=
  b`), alone or among the conditions `&&` joins. As of a hash index:
  the index holding those entities or more, and nothing in the system
  before the `for`, nor in it of other entities, changing the field or
  which entities there are. It visits them in the order they are stored
  and asks the `where` still: the same as without the index. Not a `for`
  that goes `by` a field, in turn, by what changed or along a tree, nor
  in a `gpu` system: those look at every entity.
- How it is kept the compiler chooses. Where one archetype holds its
  entities (which no sorted tree nor another clustered index keeps in
  order), no system changes the field, and rows move anyway (entities
  are destroyed, or given and taken an `apart` component), it keeps the
  archetype's rows by its values (as `clustered` does, made again where
  entities came or went), and such a `for` goes through the rows of the
  values it asks for. Else it keeps a set of entities for each value
  (`Name_bits`), mended from those whose value changed (a reactive `for`
  finds them; each entity keeps which set it is in, `part_in_Name`), and
  made anew where entities came or went or where a `gpu` system changes
  the field: such a `for` goes through the sets' words, 64 entities a
  word, those of the values it asks for at once, on many threads where
  the program is built with `--parallel`. A plain `for` over a dense
  column costs a fraction of a nanosecond an entity, where one through
  the sets costs a few for each entity it visits: it pays where few of
  the entities have the values, or the `where` asks more than that.
- Besides the names above, `Name_bits`, `Name_parts`, `Name_kept`,
  `Name_upto`, `Name_count` and `Name_update_bits` are taken. Not
  `clustered` (the compiler's choice) nor `hash`.

#### Grids

```
component Atom { x: f64, y: f64, z: f64 } capacity 32768
unique Box { size: f64, cut: f64 }

index Cells of Atom grid (x, y, z) cell Box.cut wrap Box.size

system forces() {
  for me, a: Atom, f: mut Force {
    var fx: f64 = 0.0
    for o, b: Atom near (a.x, a.y, a.z) within Box.cut in Cells
        where o != me {
      let dx = b.x - a.x         // b as seen from a: its nearest image
      ...
    }
  }
}
```

An index may hold the entities by where they are: `grid (x, y)` or
`grid (x, y, z)` in place of `by field`, fields of the first component of
one type (f32, f64, i32 or i64), with `cell` how wide a cell is at least
and, after `wrap`, how big a box is that wraps on every side (from 0 to
it). Both are worked out each time the index is made, and may read
uniques. `examples/lj/lj.ent` finds the atoms near each atom so.

- A grid of whole numbers (i32 or i64 places) has whole numbers for
  `cell`, `wrap` and `within` too, and how far things are is worked out
  to the unit, squared in an i64 (places no more than 2^31 apart). Where
  it wraps, its cells are all as wide: as many as the size cuts into
  evenly (a size of 1000 with cells at least 70 wide, 10 of 100).

- The rows are in the order of the cells, x the fastest, then y, then
  z, each with where its entity is (the fields, by their names) and what
  `{ }` copies. Without `wrap` the grid is over where the entities are
  when it is made. It has as many cells as fit, no more than its first
  component's capacity (where those would be more, they are wider).
- Its key is the cell (`Name[r].key`), and `Name_cells[c].first` the
  first row of cell `c` (with a row more at the end); `Name_grid` has how
  many cells there are on each side (`n0`, `n1`, ..), how wide they are
  (`w0`, ..) and where they start (`lo0`, ..). The entity keeps its cell
  in a field of the index's (`cell_in_Name`).
- `for e, b: Component near (x, y) within r in Name where .. { }`, in a
  `for` over entities, visits the entities of the index within `r` of a
  place, the distance of where they are taken as `<=` r: the same as a
  `for` over all of them with that in its `where`, faster. It goes over
  the cells around the place's, as many out as `r` reaches (z, then y,
  then x; round the box where it wraps), and in each over its rows; so
  in a fixed order, the same on one core and on many.
- `after me` after the index's name (`.. within r in Name after me`)
  visits of those only the entities whose row in the index is after
  that of `me`, the entity the `for` around visits, by its name (that
  `for` binds the index's first component): the same as `where
  b.row_in_Name > a.row_in_Name`, never `me` itself, about half the rows
  without testing them. Where the place is each one's own, every pair
  within `r` is visited once, from the one whose row is first: a half
  list of neighbours (`examples/lj/lj.ent`).
- In a box that wraps, an entity is seen from the place where it is
  nearest it: `b.x` is that image's x (where the box is less than twice
  `r` wide, an entity is still visited once, by its nearest image). What
  the index copies is read from its row, anything else of `b`'s
  components looked up.
- The body is that of a `for` inside a `for`: vars of the `for` around
  go round in it, and what it reads of the index is as it was made,
  before the `for` around started.
- Where the body only reads and sets vars, the rows are asked one by
  one whether they are within `r` (LLVM does many at once). Where it
  writes (a buffer's row, a send, a proc), the rows go by blocks of 64:
  which are within `r` one bit each, then the body for each of those, in
  the order of the rows; so no branch for a row that may go either way
  (`examples/lj/lj.ent`'s lists, filled so).
- `for e, b: Component between (x0, y0) and (x1, y1) in Name where .. {
  }` visits the entities of the index in a box: from the one corner to
  the other on every side (`x0 <= x <= x1`, ..; none where a corner is
  past the other), the same order as `near`, `after me` too. In a box
  that wraps, an entity is seen at its image from the lowest corner on,
  less than a box past it (`b.x` is that image): a box as wide as the
  world box or wider has every entity in it, once.
- `for e, b: Component nearest k to (x, y) in Name where .. { }` visits
  the `k` entities of the index nearest a place (an i32, none where it
  is 0 or less), the nearest first, those as near in the order of their
  rows; fewer where the index has fewer that the `where` takes (it is
  asked as they are chosen: `where o != me` leaves `me` out and still
  gives `k`). `within r` after the place takes none farther than `r`.
  Where the box wraps, how far is to the nearest image, as with `near`.
  It looks within a distance that k and a half of the entities would be
  in, were they as many everywhere, keeping the nearest k in a list in
  order, and within twice that where fewer were: the statements run
  after, so what they do changes nothing of which are chosen. No `after
  me`.
- Of a grid of whole numbers, the corners, the place and `within` are
  whole numbers too, and how far things are is worked out to the unit.

#### Morton indexes

```
component Star { x: f64, y: f64, z: f64, mass: f64 } capacity 1048576

index Tree of Star morton (x, y, z) leaf 32 clustered

system neighbours() {
  for me, a: Star, n: mut Near {
    for o, b: Star nearest 10 to (a.x, a.y, a.z) in Tree where o != me {
      ..
    }
  }
}
```

`morton (x, y)` or `morton (x, y, z)` in place of `grid (..) cell w`
holds the entities in Morton order, in cells split where they are many
(a quadtree, an octree): for entities bunched together, which a grid of
cells all as wide puts in a few cells. Its places are as a grid's (one
type, f32, f64, i32 or i64), and so are its queries: `near .. within r`,
`between .. and ..`, `nearest k to ..` (`within r` too) and `after me`,
visiting the same entities, `nearest` the same ones in the same order.
It is made as a grid is (lazy or eager, `clustered`), not `incremental`.

- `bits b` says how many steps a side is cut into, 2^b (from 1 to 31 in
  two sides, 21 in three, the most the default); `leaf l` how many rows
  a cell has before it is split, 16 by default (a cell at the finest
  level is not split); `wrap size` a box that wraps on every side (from
  0 to it), as a grid's.
- The box is the one that wraps, or over where the entities are when it
  is made, as wide on every side as on its widest (so its cells are
  cubes). An entity's key is its steps on each side, the bits taken in
  turn, x the lowest (`key_in_Name`, an i64); the rows are in the order
  of their keys.
- The cells are in `Name_cells`, the root first and then a level after
  the other: each with its rows (`first`, `count`), its `level`, its
  cells (`child` the first of them, -1 for a leaf; `kids` how many, side
  by side), `next` the first cell after all of those inside it, depth
  first (the root's that of no cell, how many there are), and the box
  its entities are in (`lo0`, `hi0`, ..). `Name_box` has where the box
  starts (`lo0`, ..), how wide it is (`side`), and its size where it
  wraps.
- `near` and `between` go down from the root by `child` and on by
  `next`, into the cells whose box the place's reach (or the box asked)
  meets, and over each leaf's rows; so in the order of the rows, the
  same on one core and on many.
- `nearest k` takes first the k rows on either side of the place's own
  key, then goes down from the root, the nearest of a cell's cells
  first, into those not farther than the list's k-th: the rows a cell
  far away has are not looked at.
- What it pays, against a grid and PBBS's octTree: `bench/points/run.py`
  (bench/RESULTS.md).

The cells can keep values of their entities, and a program can walk
them, deciding for each whether to look inside (Barnes–Hut, levels of
detail):

```
index Stars of Star morton (x, y, z) leaf 8
  cells { m: sum Star.m, mx: sum Star.m * Star.x, my: sum Star.m * Star.y,
          mz: sum Star.m * Star.z }

system gravity() {
  for me, a: Star, f: mut Force {
    var ax: f64 = 0.0
    for c in Stars.cells {
      let dx = c.mx / c.m - a.x
      ..
      if !c.leaf && c.size * c.size > Sim.theta2 * d2 { open }
      if c.leaf {
        for o, b: Star in c where o != me { .. each pair .. }
      } else {
        .. the cell as one body of mass c.m at its centre of mass ..
      }
    }
    f.ax = ax
  }
}
```

- `cells { name: sum e | min e | max e, .. }`, after the rest of the
  declaration: what each cell keeps, `e` an expression of the fields of
  the index's component (`Star.m * Star.x`), all of one type, a number;
  so of a Morton index or a k-d tree only. The leaves' are worked out from their rows,
  in the order of the rows, the others' from their cells, when the
  index is made: the same on one core and on many.
- `for c in Name.cells { .. }` visits the cells depth first from the
  root, those of a cell in the order of their keys; the cells inside one
  only where the body says `open` (which skips the rest of it, as
  `continue`; a leaf has none). `continue` goes on to the next cell
  without opening, `break` ends the walk. `open` is of the walk the
  body is in, not of a loop in it.
- A cell has `count` and `first` (its rows), `level` (the root's 0),
  `leaf`, `size` (the side of its cube) and its cube's middle by the
  names of the places (`c.x`, `c.y`, `c.z`), besides what `cells { }`
  keeps; read only, and not handed on (no `let k = c`).
- `for o, b: C in c where ..`, in a `for` over entities, visits the
  entities of cell `c`, in the order of their rows.
- A `for` with a walk in it is worth sharing out from as many entities
  as a `for` over others: as many as `Name_cells` has cells, each.
- The cells are a buffer (`Name_cells[c].child`, `.next`, `.first`, the
  sums), which a program may go over as it likes: `bench/treecode/
  groups.ent` works out treecode's lists of cells for each cube of
  bodies, a level after another, from them.
- Gravity against Barnes's treecode 1.4: `bench/treecode/run.py`
  (bench/RESULTS.md).

#### k-d trees

```
index Sites of Site kdtree (x, y, z) leaf 16 clustered
```

`kdtree (x, y)` or `kdtree (x, y, z)` in place of `morton (..)` holds the
entities in the order of a k-d tree's leaves: each cell's split in two
at the median of its entities on the side its box is widest, the half
below first (half of them, rounded down), until a cell has `leaf` (16
by default) or fewer, every leaf at one level. Its places, its queries
(`near`, `between`, `nearest k`, `after me`), its cells (`Name_cells`,
laid out as a Morton index's), `cells { }` and the walk over them are a
Morton index's, the same entities visited:

- Its cells are as even as the entities are many, wherever they bunch,
  and each cell's box is its entities' (a Morton cell's is a cube of
  the box, cut in halves); a cell's `size` is its box's widest side and
  its middle the box's.
- A cell `c`'s two cells are at `2c + 1` and `2c + 2`, a level after the
  other. Of `leaf 1`, where the entities are not a power of two, some
  leaves have none (each leaf is at the same level).
- It is made anew each time (lazy or eager, `clustered`; no `bits`, not
  `incremental`): the entities in order by each side (`for ... by`'s
  radix sort), then level by level each cell's split in each of those
  orders at its median, those below it first, in their order still;
  each row's key is its number.
- Built for a GPU (`--gpu`), where every system that reads it is a `gpu
  system` and no system on the CPU writes its places, it is made on the
  GPU, as a Morton index and a grid are, `clustered` too where the
  program has no relation (docs/indexes.md, "Made on the GPU").
- `nearest k` goes down from the root as a Morton index's does, without
  the rows around a key first (a k-d tree has no key of a place).
- What it pays, against a Morton index, PBBS's octTree and nanoflann:
  `bench/points/run.py` (bench/RESULTS.md).

#### Indexes of a relation

```
relation (Neuron)-[Synapse { weight: f32, delay: i32 }]->(Neuron) capacity 100000
index Strongest of Synapse by weight
index Pairs of Synapse by source, target

for e, n: mut Neuron {
  for (e)-[s: Synapse]->(post) by s.weight last 3 { n.out += s.weight }
  for (e)-[s: Synapse]->(post) by s.delay from 2 to 5 { n.mid += 1 }
  for (pre)-[s: Synapse]->(e) where pre == Best.who { n.linked = true }
}
```

- A loop over an entity's edges goes `by s.field` (a whole number or a
  fraction of the edge, which is named), in the order of that field,
  edges alike in it in the order they are visited in anyway (by source,
  then as they were connected). After it a slice of that order, as for
  a `for` over entities: `from a` and `to b` (`a <= value < b`), then
  `first k` or `last k` (the last k in the order, the lightest of them
  first); worked out before the loop.
- `where cond` after the arrow (and after `by`) runs the body for the
  edges where it holds. Where it says the other end is an entity that is
  the same for every edge (`where v == b`, `b` a unique's field, a `let`
  outside the loop, ..; or one of the conditions `&&` joins), the edges
  to that entity are found as below.
- `index Name of Relation by field` keeps every entity's edges in the
  order of that field, and `index Name of Relation by source, target` in
  the order of their other ends: a loop `by` the field reads the order,
  with its slice found by halving, and `where v == b` finds b's edges by
  halving in the other ends' order (where an entity has more than 32
  edges; fewer are gone over, each held against b). Without an index a
  loop `by` a field puts each entity's edges in order where it visits
  them (of `first k` and `last k`, k up to 32, only those k), and `where
  v == b` holds every edge against b: the same edges, in the same order,
  only slower. An index is made again before a query that reads it,
  where the relation was sorted since (edges came or went) or a loop
  wrote the field; out of an entity in the order of the table's runs,
  into it in that of the index by target.
- Not along a tree (`by`), nor in a `gpu` system, yet.
- What an index pays: `bench/graph/pick.ent` (bench/RESULTS.md).

#### Relations that change

A relation that systems connect or disconnect keeps its edges in order
in place, in a program with `main` (devices/edges.c): every entity's run
of edges has room after it, an edge connected goes to the end of its
entity's run (and of its target's in the index by target, where the
relation is read both ways), one disconnected is taken out and those
after it move down; so the order the loops see is the one a sort of all
the edges gives. A run without room takes it from the nearest run that
has some (every entity has room, also one with no edges yet: in a graph
that grows, the new entities' runs). All of them are sorted anew where
more than a sixteenth of the edges changed since that was last done, or
where taking room from other runs since has moved about as much as a
sort anew would (every entity and edge); `ENT_EDGES_ANEW=1` in the
environment sorts anew every time, to hold the two against each other. (A
program run by a C host keeps its edges side by side, as its header says.)

The room comes out of the relation's `capacity`: half of what it has
beyond its edges. So give a relation that changes more than it holds. Of
100,000 people with a home each, 100 move, and the next loop over their
homes takes 0.72 ms with a capacity of 100,200, 0.44 with 110,000 and
0.25 with 125,000; sorted anew every time it is 0.53. Where the room is
used up again after a few changes, as in a table that is nearly full,
ent-lang stops giving it and sorts anew, and tries again ever more seldom.

When this is done: where a `for` that connects or disconnects ends (and
when a schedule starts, for what the host connected). But a relation
that nothing reads but `for`s along its edges (`for (e)-[R]->(t)`, of
systems on the CPU, built for one process; no index of it, no tree, no
`on` its connects, no extern system without its access said) is put in
order only before such a `for`, once for all that changed since: the
edges connected wait after the runs, those of entities gone stay till
then. Where it is full before that, a connect puts it in order first,
which drops those (`test/Integration/relation_lazy.test`). So the
crawler's links (examples/http), connected all crawl long and read only
by the report, are sorted once, not 23,202 times (0.79 s of the live
crawl's 5.3 at 10⁵ pages).

#### Indexes found by the compiler

Where a `for` visits every entity of its archetypes to find those whose
field has a value the same for the whole `for` (`where b.team == t`,
`where b.kind == Kind.Bee`, `||` of such, `!=` and `&&` of such), and
an index the program does not declare would find them as it finds them
for a declared one, `ent build` says so in a remark at the `for`, naming
the declaration: a partition (`by f partition`) of an enum, a bool or a
u8, else a hash index of a whole number or a text (`by f hash`). So too
at a `for ... by f` over every entity with f's component, where more
such `for`s run (in the schedules `main` runs in its loops) than systems
change f or which entities there are: a sorted index (`by f`), which
keeps them in order, and the `for`s take their order from it instead of
sorting (as they do from a declared one only where the program reads it
itself). So too at a loop over an entity's edges `by` a field of theirs
(`index LinkByW of Link by w`) or `where` the other end is an entity
(`index LinkEnds of Link by source, target`), where more such loops run
than systems change the relation. And at a `for` inside a `for` over every entity of a component
whose `where` asks how far they are from the place of the one the `for`
around visits (`(b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y)
<= Box.r * Box.r`, two or three fields of an f32, an f64 or an i64, the
radius a unique's field or a number, or its square written out, `< 4.0`
for within 2.0; `&&` other things): a grid (`index
PNear of P grid (x, y) cell Box.r`, of the other components the `for`
binds too), and the `near` it would read
(`near (a.x, a.y) within Box.r in PNear`, the `where` still asked); only
where the order the grid gives cannot change what the `for` does (its
body only reads, and gathers into vars by `+`, `|`, `&`, `^`, `min` or
`max` of whole numbers) and the system neither moves those entities nor
changes which there are. Made, the grid is declared before the first
code after the component, and the `for` reads the `near`. An index of a
component without a capacity names another of its module, which every
entity with it has, that has one (`of Disease, Person`). An
index that nothing reads is not made, and a remark says so. With `ent
build --infer-indexes` the indexes named are made, as if the program
declared each before the first code after its component; what the program does is the same, as with any
index (docs/indexes.md, step 12). Built with `--tune trace.json` (a
trace of a run built with `--trace`), only the `for`s whose loops took
at least 1% of the traced run are named, each with how long they took. (With
`--parallel`, `--tune` also takes what a run wrote of its loops'
threads, `ENT_THREADS_PROFILE=file`: see performance.md. That names no
indexes.)

### Entities given to a fn or proc

```
component Mobj { health: i32, target: entity, born: i32 }

fn strongest(things: Mobj, me: entity) -> entity {
  var best = me
  var most = -1
  for o, other in things where o != me {
    if other.health > most {
      most = other.health
      best = o
    }
  }
  best
}

proc hurt(things: mut Mobj, me: entity, damage: i32, born: i32) {
  let target = things[me].target
  things[target].health -= damage
  things[target].target = me              // it knows who did it
  if things[target].health <= 0 {
    spawn { Mobj { health: 1, target: none, born: born } }
  }
}

system fight() {
  for e, m: mut Mobj in turn by m.born {
    m.target = strongest(Mobj, e)
    hurt(Mobj, e, 10, Next)
    Next += 1
  }
}
```

A fn or proc has no entities either, but those of a component it is
given, as it is given a buffer: the parameter's type is the component's
name, and the argument is the component, by its name.

- `name[entity].field` is the field of that entity, and nought where
  the entity is no more or has not the component (`none` for an entity,
  the first case of an enum, `false`). No `if let`: what it finds is as
  a buffer's row that is not there.
- `for e, c in name { }`, or `for c in name { }`, with `where` if it is
  to be only some: the body for every entity that has the component, in
  a fixed order. `c.field` reads it; the vars of the fn or proc around
  may be assigned in it, as in a `for` inside a `for`. One deep.
- Given `mut` (a proc only), `name[entity].field = value` sets it, and
  so `+=`, `|=` and the other assignments; where the entity has not the
  component, nothing happens. And the proc may `spawn` an entity of
  components it was given `mut`, all of them.
- Everything is at once: what is set is read back by the next line, and
  by whoever is called next.
- A fn or proc passes on what it was given, under the name it was given
  it by (`hurt(things, ..)`), and `mut` only what it was given `mut`.
- A system gives a component outside a `for`, or in one whose entities
  take turns (`in turn by`): there the order in which things are read
  and set is the program's. The entity the `for` visits is one of them:
  what a proc sets of it the body reads through its binding afterwards,
  and what the body set before the proc reads. An entity that a proc
  spawns in a turn has its own turn in the same `for`, as one that the
  body spawns has.
- The system that gives it reads the component, and with `mut` writes
  it and spawns: that is how it is ordered among the others.

Not yet: a text of such an entity read or set; `e.destroy()`, `add` and
`remove` of an entity that is not the one a `for` visits; `with` and
`without` on the `for`; an arrow or an edge in a fn or proc.

A buffer's field may say which entity (`who: entity`), as a field of a
component may: a grid of who stands where, a list of who was hit.

```
buffer Grid { who: entity } capacity 500
component Stone { cell: i32, kind: i32 }

proc push(grid: Grid, stones: mut Stone, cell: i32) {
  let next = grid[cell + 1].who            // `none` where nobody stands
  stones[next].kind += 1                   // which changes nothing
}
```

- It is given an entity like any field (`Grid[cell].who = e`, `who:
  none`), and is `none` in a row the buffer has not.
- What it holds is an id, which says nothing of whether the entity is
  still there: one that was destroyed is found no more
  (`if let`, or nought through a component a fn or proc was given).
- Such a buffer is the program's own, and is not handed to an `extern
  proc`: C is given values, not entities.

The window (`devices/window.ent`) has one, `Shapes`, and a system
`shapes` that draws its rows with one call: `examples/swarm` draws all
that moves so.

## Sets

```
set Front
set Next

system down() {
  for e, n: Node in Front {
    for (e)-[Link]->(v) {
      if let d = Depth(v).d {
        if d < 0 { Next += v }
      }
    }
  }
}

system up() {
  for e, d: mut Depth where d.d < 0 {
    var found = false
    for (u)-[Link]->(e) {
      if u in Front {
        found = true
        break
      }
    }
    if found {
      d.d = B.level + 1
      Next += e
    }
  }
}
```

A set holds entities, each once, and no order of them: a bit for each
entity the program may have (`bench/graph/graph.ent`, a breadth-first
search as GAP's, keeps the pages reached last in one).

- `set Name`, at the top level. It holds nothing at first, and is not
  part of a saved world.
- `Name += e` puts the entity in, `Name -= e` takes it out. Anywhere in
  a system: in a `for` over entities too, also in a loop of its body or
  a loop over edges, where it is there at once, from any thread. What
  the set holds when the `for` ends does not depend on the order, so the
  `for` runs on all the cores still; it does not both put entities into
  a set and take them out, nor read the set it changes (but in turn).
- `e in Name` is true where the set holds the entity, a comparison like
  `==` (`if u in Front`, `for e, n: Node where e in Seen`): a load and a
  test.
- `len(Name)` is how many it holds (a count of the bits). `Name = []`
  empties it and `Name = Other` gives it the entities of another set,
  outside a `for`.
- `for e, n: Node in Name` visits those of its entities the set holds,
  as a `for` does any: on all the cores, what it sends combined as it
  is anyway, and what it gives buffers, sums as it goes (`let x = U.f
  += ..`), the windows it takes and what it spawns in the order of its
  entities' rows. Not in turn, by a field or along a tree. Of row ids
  (no entity is ever destroyed or moved), a word of the set's bits is
  read for 64 rows, and a word of noughts costs no more: a frontier of 3
  pages of 262,143 is 4,096 words looked at. Otherwise each row's bit is
  asked.
- On many ranks each rank keeps the whole set, put together when a `for`
  over distributed entities that changes it ends (docs/ranks.md).
- In a `gpu` system (docs/gpu.md) its `for`s put entities in and take
  them out (atomically), ask `in` and go through a set, and its code
  outside them empties a set or counts it.
- Not where entities are destroyed (an entity's place is given again),
  yet; and a fn or proc does not read or change a set.

## Prefabs

```
prefab caption(says: text, size: f32, colour: i32) {
  Box { x: 0.0, y: 0.0, w: 0.0, h: 0.0 },
  Size { w: Sizing.Fit, h: Sizing.Fit },
  Stack { row: true, pad: 0.0, gap: 0.0 },
  Text { text: says, size: size, colour: colour }
}

let label = spawn {
  caption("gold", 22.0, 0xf0c85a),
  if i == 0 { GoldLabel } else { LivesLabel }
}
```

A prefab is a named list of what a `spawn` lists, with parameters. A
spawn, or another prefab, names it with a value for each parameter, and
its entries are then the spawn's, as if written there.

- Its entries are components with their values, other prefabs (declared
  before it) and `if`s; their values are worked out from its parameters
  and from what any expression can read where the spawn is.
- What a spawn lists after a prefab comes after its entries: a component
  the prefab has too takes the spawn's values (`caption(...), Size { w:
  Sizing.Grow, h: Sizing.Fit }`).
- It belongs to its module and is found like a fn; its entries name
  things as its own module does.
- `e.add(name(values))`, in a `for`, adds every component the prefab
  comes to for that entity, its `if`s decided there.

## Enums

```
enum State { Ready, Playing, Over }
enum Way { Right, Down, Left, Up }

component Ghost { way: Way, col: i32 }
unique Game { state: State }

fn back(way: Way) -> Way { ((way as i32 + 2) % 4) as Way }

system turn() {
  for g: mut Ghost where g.way != Way.Up {
    g.way = back(g.way)
  }
}

schedule frame() {
  turn() run_if Game.state == State.Playing
}
```

An enum is a type whose values are its cases, written `Way.Left`. It is a
type of its own: a `Way` goes where a `Way` is expected and nowhere else,
neither a number nor another enum's case.

- It is the type of fields, uniques, parameters, results, locals and
  vars. A field starts as the first case, as a number starts as 0.
- Values are compared with `==` and `!=`, in systems, fns and in the
  conditions of `run_if` and `main`. There is no order and no arithmetic.
- `way as i32` (or another integer type) is the number of the case, the
  first being 0, and `n as Way` the case with that number; a number no
  case has gives a value equal to none of them.
- In a text, `"{g.way}"` is the name of the case.
- An enum has 1 to 256 cases and is stored as one byte. An `extern fn` or
  `proc` takes and gives one; in the generated C header `Way` is
  `ent_Way` (a `uint8_t`) with `ent_Way_Right`, `ent_Way_Down`, ... for
  the cases, and a module `m`'s is `ent_m_Way`.
- An enum is declared before it is used. A module's enums are visible to
  the files that import it, like its other declarations.

## Math

```
import math

system orbit() {
  for p: mut Position, o: Orbit {
    p.x = o.cx + cos(o.angle) * o.radius
    p.y = o.cy + sin(o.angle) * o.radius
  }
}
```

The module `math` (devices/math.ent) has the usual functions, all fns:
they compute, and may be called wherever a fn may. A name as it is works
on `f32`, with `64` at its end on `f64` (`sin64`), with an `i` in front on
`i32`. Angles are radians.

- Written in ent-lang from what IEEE 754 rounds exactly, so the same to
  the bit on every machine and on the GPU, each also with `64`: `pow(x,
  y)`, `exp`, `log`, `log2`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`,
  `atan2(y, x)`,
  `floor`, `ceil`, `round` (halves away from 0), `trunc`, `fmod(x, y)`,
  and `sqrt64` (`sqrt` itself is built in). They follow Sun's fdlibm and
  are within an ulp of the true value, `fmod` exact; `pow`, `log64` and
  `log264` follow Arm's optimized-routines, as glibc's do (`pow64` and
  `log64` within 0.52 ulp, `log264` 0.55, `pow` 0.82). The f32 ones have shorter polynomials of their own (FreeBSD's),
  worked out in f64 and rounded once: within an ulp, and as often rounded
  right as glibc's. Their notices and licenses are in THIRD_PARTY_NOTICES.
  Where they give not a number its bits are `0x7ff8000000000000`, of
  the f32 ones `0x7fc00000`.
- Also written in ent-lang: `pi()`, `tau()` (and `pi64()`, `tau64()`),
  `radians(degrees)`, `degrees(radians)`, `abs`, `sign`, `clamp(x, low,
  high)`, `lerp(a, b, t)` (each also with `64`, and `iabs`, `isign`,
  `iclamp`), `fract`, `length(x, y)`, `distance(ax, ay, bx, by)`,
  `ipow(x, n)`.
- `min` and `max` are built in and need no import; so are `sqrt(x)` of
  an `f32` or `f64`, rounded as IEEE 754 says (as `/` is), `fma(a, b,
  c)`, a * b + c of three of the same float rounded once (an instruction
  where the machine has one, else C's `fma`), `bits_of(x)`,
  the bits of a float as a `u32` or `u64`, and `float_of(b)`, the float
  of such bits (`float_of(0x7ff0000000000000)` is the infinity of `f64`):
  what the module is written with.
- The module `wyhash` (devices/wyhash.ent, written in ent-lang on
  `mul_wide`) has wyhash's mix and wyrand's numbers at random, as Wang
  Yi's wyhash.h (final version 4.2) gives them: `wymix(a, b)`,
  `wyhash64(a, b)`, and the n-th number of a key, `wyrand(key, n)` (all
  64 bits), `wyrand_unit(key, n)` (from 0 to below 1) and
  `wyrand_below(key, n, count)`. Each is worked out from the key and `n`
  alone, so it is the same however many cores draw, in whatever order.
- A program's own fn of the same name comes before the module's; the
  module's is then `math::abs`.

## Extern fns and procs

```
extern fn noise(x: f32, y: f32) -> f32
extern proc put(line: text[126])
extern proc wait_until(due: f64) -> f64

system write() {
  for p: Print { put(p.line) }
}
system wobble() {
  for p: mut Position { p.y += noise(p.x, p.y) }
}
```

Functions implemented in C, which systems call. They take values and give
at most one back; they never get the world. So what a system reads and
writes is what its own body does, inferred and checked as always, and the C
has nothing to get wrong about it. Prefer them to extern systems.

- An `extern fn` computes like a `fn`: the same result for the same
  arguments, and nothing else. The compiler takes that on trust and treats
  a call like arithmetic: it may run on several threads at once, be moved,
  or be dropped if its value is not used. It always gives a value.
- An `extern proc` acts on the outside (output, input, the time) and may
  give a value back. It is called exactly where and as often as the
  systems say: a system that calls one keeps its place in the schedule
  among all other systems, and a `for` that calls one visits its entities
  in order, one at a time. A proc is called as a statement, or as an
  expression where it gives a value.
- A proc is called on the thread that runs the schedule, the program's
  main thread, also from a `for` and also where the program is built
  `--parallel` (a `for` that calls one is gone through on that thread):
  a device whose state is its thread's (thread-local, or a library that
  must stay on the thread it started on) may be a proc
  (test/Integration/proc_thread.test). On many ranks each partition's
  thread is its own, never the process's main thread (docs/ranks.md).
- They are called in systems and in `world`, not in `main` or a `run_if`
  condition: those read uniques, which a system has written.
- Parameters and results are numbers and bools; a parameter may also be a
  text, which C gets as `const ent_textN *`. A text argument of another
  capacity is widened or cut like anywhere else. A result may also be a
  `text` of any length (see Text of any length).
- A proc's parameter may also be a buffer, which C gets as how many rows
  it has and where each field's values are (see Buffers).
- In C, `extern proc put` is `void ent_put(const ent_text126 *line)`, and
  a module `console`'s is `ent_console_put`. `tools/ent` generates their
  declarations as `ent_extern.h` (`ent-translate
  --ent-to-c-extern-header`): the texts and the functions, without the
  world. They are also in the world's header.

Whether an extern fn keeps its word, `ent build` checks in two ways:

- **From its C or its Rust, at every build.** Each `.c` and `.cpp` of
  the modules (and of the command line) is compiled to LLVM IR by the
  compiler's own LLVM, optimised, and what LLVM finds each extern fn does
  with memory is read. So is each Rust crate: a module built by its
  `.build` next to a `Cargo.toml` (`examples/rust`), whose IR cargo makes
  (optimised, in a folder beside the cache, `ent-rust`), and each module
  of another language with an `m.emit` (Mojo: `examples/mojo`), whose IR
  is optimised as C's is. A fn that
  touches nothing but its arguments (errno aside) passes; so does one
  that only has memory and gives it back (malloc and free, Rust's `Vec`)
  or has a way out that does not return (an `abort`, a Rust panic, and
  what it does just before, saying why), and reading a flag only to
  decide whether to take that way out (has the program started? an
  assert's) is no reason either.
  Otherwise a warning at its declaration says what its C does: it is no
  fn where it writes memory of its own (a count of its calls), or memory
  it reaches through a global's pointer, plain or thread-local ("writes
  what stacks points to": a data stack, as the C Goose makes keeps, or a
  HashMap's keys in Rust); it may
  give another result for the same arguments where it reads such memory
  (a scale a proc sets); it cannot be checked where it calls what LLVM
  cannot see into (a library, another file). Where its result depends on
  its arguments alone all the same (a table filled once, a library that
  computes), the C says so by `ENT_SAME_RESULT` before the definition
  (from the generated headers), and the warning goes; in Rust (or any
  language), a static `ent_same_result_` and the fn's C name
  (`#[no_mangle] pub static ent_same_result_ent_m_f: u8 = 0;`) says the
  same, and so does an exported function of that name (in Mojo,
  `@export("ent_same_result_ent_m_f") def f() abi("C"): pass`). A fn
  defined elsewhere (an object, a module's `.build` without an `m.emit`)
  is not read; `--check-externs` names those.
- **As the program runs, with `ent build --check-externs`.** The program
  calls each extern fn twice where it calls it once, and compares the
  two results with each other and with what the same arguments gave
  before (as many as 4096 slots keep, by a hash of the arguments). Where
  they differ, it says so with the arguments and both results, at the
  fn's declaration, and stops (`abort`). It finds what the C does not
  show, in any language, for the arguments the program gives; it does
  not find output that leaves the result as it is.

## The world

```
world {
  Clock.dt = 0.25
  for i in 0..100 {
    spawn { Position { x: i as f32, y: 0.0 }, Velocity { dx: 1.0, dy: 0.0 } }
  }
}
```

The state the program starts with: statements as in a system, run once.
With `main` they run before its first step, wherever the two are declared;
the worlds of imported modules run first, the program's own last. (It is a
system `world_setup` run by a schedule `world_init`, which are therefore
taken names.) A file has at most one `world`.

The modules' worlds run in the order of the `import` lines, from top to
bottom, but a module's always after those of the modules it imports itself;
each runs once, however many files import the module. So where two modules
of which neither imports the other set the same field of a unique, the
later import decides. The compiler warns of that:

```
warning: the worlds of 'ships' and 'stones' both set 'space.Space.size', and
neither imports the other: which one lasts depends on the order of the
imports. Set it in the program's own world, or let one import the other
```

It does not where the order does not show: both set the same constant, both
only add to the field, or a module that imports both (the program, say)
sets it anew in its own world, outside any `if` or loop (`size = 300`, not
`size = size * 2`). What the order decides otherwise is not said: which
entities are spawned first, and what a world reads that another one sets.

Without `main` nothing runs by itself. A C host creates the world and then
calls the worlds one by one, in the order they are to run:
`ent_world_init(world)` runs the `world` of the program's own file **and no
other**, `ent_clock_world_init(world)` that of a module `clock`. The
compiler does not warn there, as the order is the host's.

```c
ent_world *world = ent_world_create();
ent_clock_world_init(world);   // each imported module that has a `world`
ent_world_init(world);         // the program's own, last
```

A host may make several worlds of one program (`ent_world_create`, a
library built `--shared`) and step each on a thread of its own: what a
`for` of one world sends waits on lists that are that world's
(devices/sends.c), and a world says the same as it does alone. Built for
a GPU, a process has one world. (Texts are not looked at for this yet:
devices/text.c keeps its rounds for the process.)

## Saving a world

```
import world

transient unique Menu { open: bool, line: i32 }
transient buffer Screen { pixel: u8 } capacity 64000
transient Bytes

system choose() { Saved.file = "game.sav" }
schedule slots() {
  choose()
  save_world() run_if Slot.save
  load_world() run_if Slot.load
}
```

- The module `world` (devices/world.ent) writes the world to the file
  `Saved.file` names and reads it back: every entity with all it has,
  the relations, the buffers and the uniques, as they are. A program
  goes on from a loaded world exactly as it would have from the one that
  was saved. `save_world` and `load_world` are steps of a schedule (extern
  systems): between two systems the world is whole. `Saved.ok` says
  whether the last one went well; a world that could not be read (no
  such file, a file that ends early, another program's) is left as it
  was.
- Saving does not write over the old file. The world is written to a
  second one next to it (the name with `.new` at its end), which takes
  the name when it is whole and on the disk. So if the disk is full, the
  program is killed or the power goes, the old world is still there, and
  `Saved.ok` is false where there is a program left to ask. This needs
  room on the disk for both, and the right to make a file in that
  directory.
- `transient` before `unique` or `buffer` says that it is not part of a
  saved world: it is not written, and a world that is loaded into keeps
  it as it has it. For what belongs to the machine and not to the game
  (the window device's `Window`, `Keys`, `Mouse`, the clock's `Time`),
  what is read from files anyway, what is only for a frame, and what is
  around the game (a menu). `transient Name` marks a unique or a buffer
  declared before, here or in an imported module (`transient Bytes`).
  Entities and relations are always saved, so every entity a saved field
  names is there.
- Of a column and of a buffer the rows in use are written; the rest of
  the world as it is. The file starts with a number made of the layout of
  what is saved (the names, the types, the capacities, the cases of the
  enums, the fns and procs a field may hold): after a change to what the
  program declares of that, its old files are refused.
  What is transient is no part of it: transient uniques and buffers are
  kept after all that is saved, and can be changed, added and taken
  away with the old files still read. Nor is the room a `for` works in
  (what its entities send, append and connect before it is put together
  at the loop's end) part of it: two programs that declare the same
  saved state read each other's files whatever their loops do, a
  window's view the files of the run without one. There is no carrying
  a file over to a new layout yet.
- A text of any length (`text`, see above) in a component or in a unique
  that is not transient cannot be saved yet: such a text is kept apart
  from the world. A program that imports `world` and has one is told so
  when it is built. Texts of a given length are saved like any field.
- For a C host the generated header has `ent_world_save(world, path)` and
  `ent_world_load(world, path)`, which give a bool.

## The entry point

```
main {
  setup()
  loop {
    frame(Clock.dt)
  } until Clock.frame == 8 || Quit
  report()
}
```

A program with `main` runs on its own: the world is created, the steps run
in order, and the program returns 0. A step is a schedule call, whose
arguments are expressions over uniques, or a `loop`: it runs its steps,
then stops if the `until` condition (a bool over uniques) holds, so its
body runs at least once and the condition sees what it did. Without
`until` it repeats forever. `main` comes after the schedules it runs; the
`world`, if there is one, is set up first.
Without `main` the program is run by a C host through the generated
header, as before.

## Not yet supported

`device` declarations, optional bindings
(`T?`): each is reported as "not supported yet" where it would start. Of relations, not
yet: joins over relation variables, accumulating into a unique and
connecting inside an edge loop, disconnecting by pair, and of trees what
Trees above lists.
