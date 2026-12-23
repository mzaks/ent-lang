"""`ent test` with its cache. Whether a suite was built is told by the
compiler's own runs, through a `clang` that writes them down."""
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

ent = os.path.abspath(sys.argv[1])
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder).resolve()
    cache = root / "cache"
    built = root / "built"
    cc = root / "cc"
    cc.write_text(f'#!/bin/sh\necho x >> "{built}"\nexec {shutil.which("cc")} "$@"\n')
    cc.chmod(cc.stat().st_mode | stat.S_IXUSR)
    env = dict(os.environ, ENT_CACHE=str(cache), ENT_CC=str(cc))

    def run(*args, code=0, cwd=root, **more):
        """What it says, and whether it linked a suite."""
        built.write_text("")
        done = subprocess.run([sys.executable, ent, "test", *map(str, args)], cwd=cwd, text=True,
                              env=dict(env, **more), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert done.returncode == code, done.stdout
        return done.stdout, bool(built.read_text())

    def kept():
        return len(list((cache / "tests").iterdir())) if (cache / "tests").exists() else 0

    (root / "sum.ent").write_text("extern fn twice(x: i32) -> i32\n"
                                  "fn more(x: i32) -> i32 { twice(x) + 1 }\n")
    (root / "sum.c").write_text('#include "ent_extern.h"\n#include "factor.h"\n'
                                "int32_t ent_sum_twice(int32_t x) { return x * FACTOR; }\n")
    (root / "factor.h").write_text("#define FACTOR 2\n")
    suite = root / "sum_test.ent"
    suite.write_text("""import sum
test "more" { when {} then { assert more(3) == 7 } }
property "small" {
  given { let x = any(i32, 0, 100) }
  when {}
  then { assert x < 90 }
}
""")

    # Nothing kept where it is not to be.
    assert run("--no-cache", "--exact", "more", "sum_test.ent")[1] and not cache.exists()

    only = ("--exact", "more", "sum_test.ent")
    assert run(*only)[1] and kept() == 1
    said, again = run(*only)
    assert not again and "1 passed, 0 failed" in said and kept() == 1

    # What was built is of all the tests, for any seed: they run each time.
    said, again = run(
        "--properties-only", "--seed", 42, "--cases", 200, "sum_test.ent", code=1)
    assert not again and "FAIL" in said, said
    assert run("--properties-only", "--seed", 42, "--cases", 200, "sum_test.ent", code=1)[0] == said

    # Each thing it is made of, changed and changed back.
    for path, old, new in ((suite, "== 7", "== 8"), (root / "sum.ent", "+ 1", "+ 2"),
                           (root / "sum.c", "* FACTOR", "* 5"), (root / "factor.h", "2", "3")):
        text = path.read_text()
        path.write_text(text.replace(old, new))
        said, again = run(*only, code=1)
        assert again and "0 passed, 1 failed" in said, (path, said)
        assert not run(*only, code=1)[1], "a suite that fails is kept as well"
        path.write_text(text)
        said, again = run(*only)
        assert not again and "1 passed" in said, (path, said)

    # Another way to build it is another suite, and so is another path to
    # it: a failure says where it is as it was asked for.
    assert run(*only, ENT_CFLAGS="-O1")[1]
    assert run("--parallel", *only)[1]
    suite.write_text(suite.read_text().replace("== 7", "== 8"))
    assert " sum_test.ent" in run(*only, code=1)[0]
    away = root / "away"
    away.mkdir()
    said, again = run("--exact", "more", "../sum_test.ent", cwd=away, code=1)
    assert again and "../sum_test.ent" in said, said
    suite.write_text(suite.read_text().replace("== 8", "== 7"))

    # Coverage builds its own, and does not leave it for the others.
    before = kept()
    assert run("--coverage", *only)[1] and run("--coverage", *only)[1] and kept() == before
    assert not run(*only)[1]

    # A cache that cannot be written is no reason not to test.
    blocked = root / "blocked"
    blocked.write_text("")
    assert "1 passed" in run(*only, ENT_CACHE=str(blocked))[0]
