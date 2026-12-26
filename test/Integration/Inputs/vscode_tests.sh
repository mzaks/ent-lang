#!/bin/sh
# Optional GUI smoke test. Run from the repository root after building the VSIX.
set -eu
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
mkdir -p "$d/project/.vscode"
unzip -q "${1:-build/dist/ent-lang-0.11.0.vsix}" -d "$d/package"
python3 - <<'PY' >"$d/project/.vscode/settings.json"
import json, os
print(json.dumps({"ent.test.path": os.path.abspath("tools/ent"),
                  "ent.server.path": os.path.abspath("build/bin/ent-lsp")}))
PY
cat >"$d/project/a case_test.ent" <<'ENT'
// test "ignored" {}
test "ball" { assert true }
test "ball moves" {
  when {}
  then {
    assert 4 == 5
  }
}
generator proc choose() -> i32 {
  let n = any(i32, 0, 100)
  n
}
property "threshold" {
  given { let n = choose() }
  when {}
  then { assert n < 7 }
}
ENT
cp examples/testing/motion.ent "$d/project/motion.ent"
cat >"$d/project/client.ent" <<'ENT'
import motion
import motion
system inspect() { for p: Position { let value = p.x } }
ENT
cp examples/hello.ent "$d/project/hello world.ent"
export ENT_CACHE="$d/cache"
code --wait --new-window --disable-gpu --disable-workspace-trust --disable-extensions \
  --user-data-dir="$d/config" --extensions-dir="$d/ext" \
  --extensionDevelopmentPath="$d/package/extension" \
  --extensionTestsPath="$PWD/test/Integration/Inputs/vscode_tests.js" "$d/project"
if ! test -f "$d/project/passed"; then
  tail -30 "$d"/config/logs/*/window1/renderer.log >&2
  exit 1
fi
