# ent-lang for Visual Studio Code

Open a saved `.ent` file to use syntax highlighting and snippets for
`component`, `system`, `schedule`, `for` and `spawn`.

Install the [SDK for Linux or macOS](https://github.com/mzaks/ent-lang/blob/main/packaging/QUICKSTART.md)
or build ent-lsp from source. Run `ent doctor` in a terminal to check the SDK.
The extension discovers the server in an open checkout, on PATH or under
`~/.local`. Set `ent.server.path` to choose another executable. Use
**ent-lang: Restart the language server** after installing an SDK.

With the matching server, use Ctrl+Space for declarations, local bindings
and keywords. Try `p.` inside a query, `Window.` after importing `window`,
or `module::` for imported names. Completion and hover show
declarations, source comments and relevant module examples. Calls show
parameter hints and documentation.

Enable inlay hints to see inferred binding types. Semantic highlighting
distinguishes components, fields, systems and schedules when the theme
supports it. Completion also works inside unfinished interpolations.
Use **Organize Imports** to sort and deduplicate plain import groups and
remove unused function-only modules. Comments and world initializers
separate groups.

**Format Document** applies the spacing rules of `ent fmt` and uses your
editor's indentation settings. Choose two spaces to match the CLI. It
preserves line breaks within the program and the text of string literals. Hover over a system to see access and scheduling details.
Hover over a local variable or expression operator to inspect its type.
Go to Definition works on local bindings and across modules. Rename Symbol
and Find All References work across workspace declarations and fields.
Search for `Position.x` in workspace symbols. Hover for readers and writers,
then use Go to Implementation to navigate to systems or prefabs. On a system
the same command lists schedules and related systems.

### Native debugging

Set a gutter breakpoint in an ent-lang program and press F5. Choose **ent-lang** if
prompted. Use the Call Stack, Variables and Watch panels to inspect the
current statement, the caller, local bindings and world values. Breakpoints
are verified when compilation finishes. The adapter runs `ent dap` using
the same CLI setting as Test Explorer.

This `.vscode/launch.json` configuration debugs a file with `main`.

```json
{
  "version": "0.2.0",
  "configurations": [
    { "type": "ent", "request": "launch", "name": "ent-lang", "program": "${file}" }
  ]
}
```

Add `"stopOnEntry": true` to pause immediately. In a test file, add
`"test": "the exact test title"`. The debugger supports serial native runs
and field reads such as `p.x` and `Position(ball).x` in Watch.
Expand an entity under Locals or World to see components and typed fields.
Expand entity-valued fields to follow references. World groups entities
by archetype and loads large groups in pages. Use the terminal actions below for interactive
program input or text commands.

To stop only for selected entities or frames, edit a gutter breakpoint and
enter a condition such as `p.x > 3 && v.dx > 0`, `current == #0` or
`clock.Time.frame == 3`. Conditions support field reads, numeric comparisons
and short-circuit boolean logic. A missing value pauses execution with an
explanation in the Debug Console.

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
