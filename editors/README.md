# ent-lang in an editor

Three things, which the editors share:

- `tools/ent-lsp`, the language server, built with the compiler as
  `build/bin/ent-lsp`. It runs the compiler's front end on a file as it
  changes and tells the editor
  - the errors and warnings of the importer, the verifier, scheduling and
    lowering, where they are;
  - quick fixes for missing `mut`, misspelled components and query fields,
    and missing imports for components, unique resources, tags, functions and systems. Open the
    editor's code actions on the highlighted name to review and apply a fix.
    Ambiguous suggestions are skipped. The same hints appear in `ent check`;
  - completions for imports, keywords, top-level names, parameters, local
    bindings and query variables, including imported names after `module::`;
  - fields after a query binding or unique resource (`p.`, `Window.`), enum
    cases, and remaining fields in a component initializer;
  - component suggestions for query bindings and spawns, system and
    schedule names inside schedules, and signature help inside calls;
  - **Format Document** uses the same spacing rules as `ent fmt` and honors
    the editor's indentation settings. Choose two spaces for CLI parity.
    The formatter preserves line breaks within the program and skips
    edits while delimiters or string literals are incomplete.
  - the outline of a file;
  - where a name is declared, also in an imported module (go to
    definition);
  - on hovering over a name: its declaration with the comment above it,
    and for a system what it reads and writes, whether it acts on the
    outside, and what it waits for in a schedule and why.

  Try completing `import clo` and selecting `clock` to preview a module.
  With `import window`, complete `window::cir` or hover over `circle` for its
  declaration, description and an example. Signature help shows the same
  notes as you enter arguments. Fields show their owner and type, with
  comments from the field or its declaration when available.

  For your own modules, start the file with a `//` description. Separate
  example blocks with a bare `//` line and indent their code by two spaces
  after the usual `// ` prefix. Examples appear on imported declarations
  whose names occur in the example. Place additional comments immediately
  above individual declarations or fields.

  Hover over a local to see its inferred type. Hover over an operator
  to inspect the result type of that expression. The importer records
  types as it compiles, including contextual conversions, tuple elements
  and rows returned by functions. For example, after `let point = road[i]`,
  typing `point.` suggests the fields of the row. When a file is incomplete,
  types are available up to the point where the compiler stopped. The
  server also scans open scopes for names while editing.

  Go to Definition works on local variables, parameters and query bindings.
  In `p.x`, navigating from `p` selects its binding. Navigating from `x`
  selects the field in its component declaration, including in an imported
  module. This also works for field names in `spawn` initializers, unique
  resources and enum cases.

  **Find All References** follows a local binding within its scope or
  a declaration across workspace modules. **Rename Symbol** previews
  changes to local variables, parameters, query bindings, workspace
  declarations and fields. It preserves module qualifiers and checks
  proposed edits together against the compiler front end. Resolve errors
  in affected files first. External declarations are excluded from rename.

  The server reports up to eight errors of a file, also past an import it
  cannot find: a misspelled one is read as the module that was meant, and
  without one like it only errors that cannot come from the missing module
  are reported. While a file does not parse, its words
  alone say what it and the modules it imports declare: the outline, going
  to a definition and the declaration on hovering stay, and what a system
  reads and writes is what it was when the file last parsed. Ordinary diagnostics read imported modules from disk. Workspace
  navigation and rename use open revisions of existing module files.

  Modules are looked for next to the importing file, in the directories
  given with `-I`, in `devices/` and in `lib/` (next to `build/`, or where
  `ENT_DEVICES` and `ENT_LIB` say). One that is in none of these is looked
  for in the whole project (the folder that is open, or the repository in
  it that the file is in; not in hidden folders, `build`, `dist`,
  `node_modules` and `target`): in the folder that has the most of what the
  file does not find, then the nearest. A note at the import says which it
  is and the `-I` to build with. `tools/ent` does not guess: it needs that
  `-I`.

  A file without `main` is a module: that a component of it has no capacity
  is no error there, as the program that imports it may give one
  (`default_capacity`, `capacity Name N`). In a file with `main` it is.

- `editors/tree-sitter-ent`, the grammar for tree-sitter with its queries
  (colours, outline, brackets, indentation), for Zed and the other editors
  that use tree-sitter. `src/` is generated: after changing `grammar.js`,

  ```sh
  cd editors/tree-sitter-ent && tree-sitter generate
  for f in ../../examples/*.ent ../../devices/*.ent; do tree-sitter parse -q "$f"; done
  ```

  (the second line says nothing if every file parses).

- `editors/vscode/syntaxes/ent.tmLanguage.json`, the TextMate grammar for
  VS Code's colours.

Both grammars take more than the compiler does; what is wrong is for the
language server to say.

## Editing in Zed and VS Code

The shared server provides these features after you open an `.ent` file.
Rebuild `ent-lsp` and restart the language server to pick up changes.

- **Inlay hints** show the compiler's inferred type next to a binding,
  such as `: f32` after `speed` in `let speed = p.x * 2.0`. Explicit
  annotations stay as written. Enable inlay hints in your editor to see them.
- **Semantic highlighting** distinguishes components, fields, enum cases,
  functions, systems, schedules, parameters and locals. The editor and
  theme determine how semantic tokens appear.
- **Organize Imports** sorts and deduplicates groups of plain imports.
  Blank lines, commented imports, unresolved modules, modules with imports
  of their own and world initializers separate groups. In a file that
  parses, the action can remove unused modules consisting only of function
  definitions. It leaves other potentially stateful imports in place.
  The action appears when there is an edit to make.
- **Completion** works inside an unfinished interpolation. Try typing
  `"speed {v.` inside a query that binds `v`. Ordinary text and escaped
  braces stay quiet. A component lookup such as `Position(ball).` can
  still suggest fields when a previous error interrupted type inference.

## Workspace and ECS navigation

Open the project folder in Zed or VS Code and restart the ent-lang
server after rebuilding it. Both editors use standard language server commands.

1. Open **Go to Symbol in Workspace** (Zed's project symbols) and search
   for `Position.x`. Choose the field in `examples/testing/motion.ent`.
2. Hover over `x` to see which systems read and write it. Hover over
   `Position` to see query membership, exclusions, additions, removals
   and direct prefab uses where applicable.
3. Use **Go to Implementation** on that field to reach the `move` system
   and the `moving` prefab. **Find All References** shows individual
   source occurrences, including field initializers and test assertions.
4. On a system, hover for schedule membership and compiler-reported
   dependencies in both directions. **Go to Implementation** lists the
   corresponding schedules and systems. **Go to Definition** still opens
   the declaration.
5. Preview **Rename Symbol** on `x`. The field changes in the module
   and its importing tests. The prefab parameter also named `x` stays put.

The index scans ent-lang files in workspace folders using the module search
exclusions above. Semantic requests analyze the defining file and direct
importers on background threads and keep the results. An edit
re-analyzes the edited file and the files that import it. Hovering over
a declaration from a widely imported module answers at once and says how
many files are still being read. Hover again for the full list.
References and rename answer when every file they need is ready; the
editor can be used meanwhile. A repository inside the project's own is
not part of it.
Incomplete files may have partial results. A reusable module can show
field accesses even before an importing program supplies an archetype.
Schedule dependencies reflect the compiler's reported waits, which
depend on the program being scheduled.

## Native debugging in Zed and VS Code

Both editors launch `ent dap` over standard input and output. Use the
editor's debugger for gutter breakpoints, the call stack, Locals, World
and Watch. The existing **Debug Program** action opens the terminal
debugger, which still accepts commands such as `entities` and `print`.

### Try the motion test

1. Open this repository as a workspace and open `examples/testing/motion.ent`.
2. Click the gutter at line 8, on `p.x += distance(v.dx, dt)`.
3. In Zed, run **debugger: start** and select **ent-lang: Motion Test**.
   In VS Code, select **ent-lang: Motion Test** in Run and Debug and press F5.
4. In Locals, expand `current` → `motion.Position` → `x` to see 2. Expand
   `p` to inspect its fields directly. Add `p.x` and `v.dx` to Watch.
5. Select the calling test frame and evaluate `Position(ball).x`. Continue
   to the next hit to see the position change to 5.

Under **World**, expand an archetype to see its live entities. Expand an
entity by ID to see the components it currently has, then expand a component
to see typed fields. Tags appear as leaves. Large archetypes are grouped by
row range, with up to 20 entities in a page. An entity ID is independent
of its row. Pages are fetched as you open them and refreshed at each stop.

Expand an entity-valued field to follow its target. For example, if
`Aim(link).target` points to an entity with a `Life` component, add
`Life(Aim(link).target).hp` to Watch. A `none` field has no children.
A reference to a destroyed entity expands to **No longer live**.

To debug a program, open a file containing `main` and choose **ent-lang: Active File**.
For example, set a breakpoint on the print statement in `examples/hello.ent`
and watch `clock.Time.frame`. Breakpoints are verified after compilation.
Use Step Into to enter a system or procedure, Step Over to stay in the
current frame, or Step Out to return to the caller. Pure functions and
schedules have no separate frames. Pause takes effect at an instrumented
location, so it can wait for an external call to return.

### Conditional breakpoints

In Zed or VS Code, edit a gutter breakpoint and enter a condition. For
**ent-lang: Motion Test**, set `p.x > 3` on line 8 of `examples/testing/motion.ent`.
The first visit has `x = 2` and runs without interruption. The second stops
before the update, with `x = 5`.

| Condition | When the debugger stops |
| --- | --- |
| `p.x > 3 && v.dx > 0` | A ball beyond 3 is moving right. |
| `current == #0` | The query visits entity 0. |
| `clock.Time.frame == 3` | The statement runs on frame 3. |
| `a.target != none && Life(a.target).hp <= 0` | A target is present and has no health left. |

Conditions read fields, local bindings and world values in the current
frame. Use numbers, booleans, entity IDs, `none`, comparisons, parentheses,
`!`, `&&` and `||`. Boolean operators short-circuit. A false condition
doesn't suppress manual stepping or a failed assertion. Invalid syntax
leaves the breakpoint unverified. If a value cannot be read, execution
pauses and the debug console explains the error.

The adapter checks conditions at each visit. Very frequent breakpoints
can slow a loop. Conditions are available in the native editor debugger.
The terminal `break` command sets unconditional line breakpoints.

### Launch configuration

The workspace includes [.zed/debug.json](../.zed/debug.json) and
[.vscode/launch.json](../.vscode/launch.json). Copy the relevant entry into
your own project. For Zed, use the following array in `.zed/debug.json`.

```json
[
  {
    "label": "ent-lang: Active File",
    "adapter": "Ent",
    "request": "launch",
    "program": "$ZED_FILE",
    "stopOnEntry": true
  }
]
```

For VS Code, use the following object in `.vscode/launch.json`.

```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "ent-lang: Active File",
      "type": "ent",
      "request": "launch",
      "program": "${file}",
      "stopOnEntry": true
    }
  ]
}
```

Use `cwd`, `args`, `env` and `include` for the working directory, program
arguments, environment and module search paths. To debug a test, set
`program` to its source file and `test` to the exact title without ent-lang
quotes. A property also accepts numeric `seed` and `case`. A failed check
stops automatically. Continue to let the test runner report the failure.

The debugger launches serial native programs and tests. Watch accepts
binding names, world values, field access such as `p.x`, and component
reads such as `Position(ball).x`. Qualify ambiguous names with their module.
Interactive program input, attaching to a running process, hit counts,
logpoints and arbitrary expression evaluation are unsupported. Program output appears in the debug console.

## VS Code

Install the matching [SDK](../packaging/QUICKSTART.md) and the extension, whose
VSIX is with the SDK in each [release](https://github.com/mzaks/ent-lang/releases).
From the directory containing the VSIX run

```sh
code --install-extension ent-lang-0.11.0.vsix
```

Alternatively use **Extensions: Install from VSIX** in the command palette.
Open a trusted folder with a saved `.ent` file. Try Ctrl+Space, hover over a
system or choose **Format Document**. Snippets include `component`, `system`,
`for`, `spawn`, `schedule`, `test` and `scenario`.
Completion and formatting require a server built with these features. After
upgrading the SDK, use **ent-lang: Restart the language server**.

The extension checks `ent.server.path`, then `build/bin/ent-lsp` in open
folders, then PATH, then the default SDK installation under `~/.local`.
Set `ent.server.arguments` for additional module paths such as
`["-I", "/path/to/modules"]`.

### Running a program in VS Code

Open a saved ent-lang file containing `main`, such as `examples/hello.ent`.
Click **Run Program** above `main`, use the play button in the editor
toolbar, or choose **ent-lang: Run Program** from the Command Palette.
VS Code saves edits and runs `ent run` on that file in the integrated
terminal. The command uses the same CLI setting as tests (`ent.test.path`).

Choose **Debug Program** above `main` or **ent-lang: Debug Program** in the
Command Palette. In the terminal, type `s` to enter a system, `n` to reach
the next schedule checkpoint, `locals` to inspect bindings, `c` to resume
or `q` to stop the program.

To start at a particular line in the file containing `main`, put the cursor
on a statement and choose **ent-lang: Debug Program to Cursor**. At a
debugger prompt, type `break 14` or `break clock.ent:33`, then `c` to
continue. Use `breakpoints` to list stops and `delete 1` to remove one.

### Running tests in VS Code

Open the Testing view to discover `*_test.ent` files in a trusted
workspace. Opening a saved ent-lang file also discovers tests in it.
Run a case from the gutter or select **Test: Run Test at Cursor**.
Use Test Explorer to run a file, a selection or the whole workspace.
Properties appear alongside tests. To repeat a failure, place the cursor inside
the property and run **ent-lang: Replay Last Property Failure at Cursor**.
Replay regenerates the saved case against your current code.

Place the cursor in a test and choose **ent-lang: Debug Test at Cursor**
to inspect a failed check in the integrated terminal. **ent-lang: Step
Through Test at Cursor** pauses before and after each `run` and at
assertions. **ent-lang: Debug Last Property Failure at Cursor** replays
the saved trial. Type `world`, `entities` or `help` in the terminal.
Use `s` to enter systems and procedures, `n` for the next test checkpoint,
`c` to resume or `q` to dismiss further prompts. Type `locals` to see visible
bindings, `print dt` to inspect one value, or `current` to inspect the entity
being processed.

Run **ent-lang: Coverage for Test File** or **ent-lang: Coverage for Project**
to see missed lines in the editor and Problems panel. The ent-lang coverage
output shows totals. Use **ent-lang: Clear Coverage** to remove the warnings.
The CLI and language server must use the same SDK and cache directory.

With a test file active, run **ent-lang: Preview Mutations in Test File**
or **ent-lang: Mutate Test File**. **ent-lang: Mutate Project** runs the
active workspace folder's suites. The ent-lang mutations output shows progress.
Survivors and timeouts appear as warnings in Problems. Editing ent-lang code
or running **ent-lang: Clear Mutation Diagnostics** clears the warnings.
Failed assertions include the ent-lang message and a link to the source.
The extension saves edited files before running and compiles each
selected file once.

Use a matching ent-lang CLI with `ent test --report`. The extension checks
`ent.test.path`, then `tools/ent` in the test's workspace folder,
then PATH and the SDK under `~/.local`.

### Build a VSIX from source

From the repository root with Node.js and npm installed, run

```sh
mkdir -p build/dist
cd editors/vscode
npm ci
npx --yes @vscode/vsce@3.6.0 package --out ../../build/dist/
```

To check the packaged extension from the repository root, run
`sh test/Integration/Inputs/vscode_tests.sh`. This opens a temporary VS Code
window, runs the fixture in Test Explorer and at the cursor, checks a
failure's location and closes the window. It needs `code`, `unzip` and the
local compiler build.

## Zed

Zed builds the extension itself, for which it needs Rust installed with
[rustup](https://rustup.rs). In `editors/zed/extension.toml`, `rev` is the
commit of this repository whose grammar Zed fetches; to try a clone as it
is, point `repository` at it (`file:///path/to/ent-lang`) and `rev` at one
of its commits. Then, in Zed: "zed: install dev extension", and choose
`editors/zed`.

The extension starts the server the settings name, else `ent-lsp` from the
`PATH`, else `build/bin/ent-lsp` of the project:

```json
{ "lsp": { "ent-lsp": { "binary": { "path": "/path/to/build/bin/ent-lsp" } } } }
```

### Running a program in Zed

Open a file containing `main`, such as `examples/hello.ent`. Click the
run button beside `main` or choose **ent-lang: run program** in the task picker.
Zed saves edits and runs `ent run` on the active file in the terminal.
The task uses `./tools/ent` in a checkout or `ent` on your PATH.

Choose **ent-lang: debug program** from the run menu beside `main` or the task
picker. In the terminal, type `s` to enter a system, `n` to reach the next
schedule checkpoint, `locals` to inspect bindings, `c` to resume or `q` to
stop the program.

To start at a particular line in the file containing `main`, put the cursor
on a statement and choose **ent-lang: debug program to cursor** in the task
picker. At the debugger prompt, use `break 14` or `break clock.ent:33`,
then `c` to continue. Type `breakpoints` to list stops.

### Running tests in Zed

Open an ent-lang project and use the outline to find a `test` or `property` by title.
Click the run button beside its declaration to run just that case.
For a failing property, choose **ent-lang: replay last failure of …** from its
run menu to regenerate the same case after editing your code.
The task passes the quoted source title through the environment and
matches it exactly, including any escapes. In the task picker, choose
**ent-lang: test file** for the active file, **ent-lang: list tests** for the
project's test locations or **ent-lang: test project** for all discovered cases.
The tasks save edited buffers first and use `sh` and the worktree's
`./tools/ent` if present, otherwise `ent` on PATH. Open the repository
root to use the checkout's driver.

The run menu also offers **ent-lang: debug**, **ent-lang: step through** and, for
properties, **ent-lang: debug last failure of**. Enter commands in the task
terminal. Try `entities Position` and `n` in the last motion test to see
how a system changes the ball's position. Use `s` to enter the system.
Type `locals` for visible bindings, `print dt` for one value, or `current`
for the entity being processed. Use `help` to list commands.

Choose **ent-lang: coverage for test file** or **ent-lang: coverage for project**
to mark missed lines in open ent-lang files. **ent-lang: clear coverage** removes
the marks. Restart Zed after updating the SDK so it loads the new server.

For mutation testing, choose **ent-lang: preview mutations in test file**,
**ent-lang: mutate test file** or **ent-lang: mutate project** in the task picker.
The final review lists survivors and timeouts with terminal links to source.

The terminal prints `file:line:column` for declarations and failed
assertions. Use Zed's terminal link action to jump to the source.
To try the same commands from a checkout, run
`tools/ent test --list --locations` or
`tools/ent test --exact "distance scales with time" examples/testing`.

### Grammar and icons

The queries in `editors/zed/languages/ent` are copies of those in
`editors/tree-sitter-ent/queries`; a test keeps them the same.

Zed shows a file's icon by its icon theme, and takes one theme at a time:
the extension brings "ent-lang Dark" and "ent-lang Light"
(`icon_themes/ent-lang.json`), which have the icon for `.ent` files and
Zed's own for everything else. Choose one with "icon theme selector:
toggle". The icons in `editors/zed/icons` are copies of those of the VS
Code extension, and `docs/ent-lang.svg` of its big one; the test keeps
these the same too.
