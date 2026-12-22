# ent-lang for Visual Studio Code

Open a saved `.ent` file to use syntax highlighting and snippets for
`component`, `system`, `schedule`, `for` and `spawn`.

Install the [Linux SDK](https://github.com/mzaks/ent-lang/blob/main/packaging/QUICKSTART.md)
or build ent-lsp from source. Run `ent doctor` in a terminal to check the SDK.
The extension discovers the server in an open checkout, on PATH or under
`~/.local`. Set `ent.server.path` to choose another executable. Use
**ent-lang: Restart the language server** after installing an SDK.

With the matching server, use Ctrl+Space for declarations, local bindings
and keywords. Try `p.` inside a query, `Window.` after importing `window`,
or `module::` for imported names. Completion and hover show
declarations, source comments and relevant module examples. Calls show
parameter hints and documentation.
**Format Document** applies the spacing rules of `ent fmt` and uses your
editor's indentation settings. Choose two spaces to match the CLI. It
preserves line breaks within the program and the text of string literals. Hover over a system to see access and scheduling details.
Hover over a local variable or expression operator to inspect its type.
Go to Definition works on local bindings and across modules. Rename Symbol
updates local variables, parameters and query bindings in the current file.

### Running tests in VS Code

Open the Testing view to discover `*_test.ent` files in a trusted
workspace. Opening a saved Ent file also discovers tests in it.
Run a case from the gutter or select **Test: Run Test at Cursor**.
Use Test Explorer to run a file, a selection or the whole workspace.
Failed assertions include the Ent message and a link to the source.
The extension saves edited files before running and compiles each
selected file once.

Use a matching Ent CLI with `ent test --report`. The extension checks
`ent.test.path`, then `tools/ent` in the test's workspace folder,
then PATH and the SDK under `~/.local`.
