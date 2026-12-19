# ent-lang in an editor

Three things, which the editors share:

- `tools/ent-lsp`, the language server, built with the compiler as
  `build/bin/ent-lsp`. It runs the compiler's front end on a file as it
  changes and tells the editor
  - the errors and warnings of the importer, the verifier, scheduling and
    lowering, where they are;
  - the outline of a file;
  - where a name is declared, also in an imported module (go to
    definition);
  - on hovering over a name: its declaration with the comment above it,
    and for a system what it reads and writes, whether it acts on the
    outside, and what it waits for in a schedule and why.

  It knows what a program declares at its top level (components, uniques,
  enums, relations, archetypes, systems, fns, schedules), not yet locals,
  parameters, fields or the cases of an enum. It reports the first error
  of a file, as the compiler does. While a file does not parse, its words
  alone say what it and the modules it imports declare: the outline, going
  to a definition and the declaration on hovering stay, and what a system
  reads and writes is what it was when the file last parsed. An imported
  module is read as it is on disk.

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

## VS Code

```sh
cd editors/vscode
npm install
ln -s "$PWD" ~/.vscode/extensions/ent-lang     # then restart VS Code
```

The extension starts `build/bin/ent-lsp` of a folder that is open, else
`ent-lsp` from the `PATH`; `ent.server.path` and `ent.server.arguments` in
the settings say otherwise. "ent-lang: Restart the language server" is in
the command palette. A `.ent` file has the language's icon in the file
tree and on its tab (`icons/ent-light.svg`, `ent-dark.svg`), and the
extension the big one (`ent-lang.png`, drawn from `ent-lang.svg`).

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

The queries in `editors/zed/languages/ent` are copies of those in
`editors/tree-sitter-ent/queries`; a test keeps them the same.

Zed shows a file's icon by its icon theme, and takes one theme at a time:
the extension brings "ent-lang Dark" and "ent-lang Light"
(`icon_themes/ent-lang.json`), which have the icon for `.ent` files and
Zed's own for everything else. Choose one with "icon theme selector:
toggle". The icons in `editors/zed/icons` are copies of those of the VS
Code extension, and `docs/ent-lang.svg` of its big one; the test keeps
these the same too.
