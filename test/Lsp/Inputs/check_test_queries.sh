#!/bin/sh
set -eu
command -v tree-sitter >/dev/null 2>&1 || exit 0
cd "$1"
tree-sitter query queries/runnables.scm ../../examples/hello.ent | grep -q ' - run,.*main'
file=../../examples/testing/motion_test.ent
tree-sitter parse -q "$file"
captures=$(tree-sitter query queries/runnables.scm "$file")
test "$(printf '%s\n' "$captures" | grep -c ' - run,')" = 4
printf '%s\n' "$captures" | grep -q 'ent_test,.*"a ball moves across two half steps"'
tree-sitter query queries/outline.scm "$file" | grep -q 'name,.*"distance scales with time"'
file=../../examples/testing/teams_test.ent
tree-sitter parse -q "$file" ../../examples/testing/reversal_test.ent
captures=$(tree-sitter query queries/runnables.scm "$file")
printf '%s\n' "$captures" | grep -q 'ent_test,.*"active players score for their assigned team"'
outline=$(tree-sitter query queries/outline.scm "$file")
printf '%s\n' "$outline" | grep -q 'name,.*player'
printf '%s\n' "$outline" | grep -q 'name,.*"active players score'
tree-sitter query queries/highlights.scm "$file" | grep -q 'function.builtin,.*any'
