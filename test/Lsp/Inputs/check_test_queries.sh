#!/bin/sh
set -eu
command -v tree-sitter >/dev/null 2>&1 || exit 0
cd "$1"
file=../../examples/testing/motion_test.ent
tree-sitter parse -q "$file"
captures=$(tree-sitter query queries/runnables.scm "$file")
test "$(printf '%s\n' "$captures" | grep -c ' - run,')" = 4
printf '%s\n' "$captures" | grep -q 'ent_test,.*"a ball moves across two half steps"'
tree-sitter query queries/outline.scm "$file" | grep -q 'name,.*"distance scales with time"'
