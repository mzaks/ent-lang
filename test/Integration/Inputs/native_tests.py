"""Exercise discovery, failure reporting and isolation in a scratch project."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

driver = Path(sys.argv[1]).absolute()
os.environ["ENT_BIN"] = str(Path(shutil.which(sys.argv[2])).parent)
os.environ["LLVM_PREFIX"] = str(Path(shutil.which(sys.argv[3])).parents[1])


def run(*args, status=0):
    result = subprocess.run([sys.executable, driver, *args], text=True, timeout=60,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert result.returncode == status, (args, result.stdout)
    return result.stdout


with tempfile.TemporaryDirectory() as work:
    os.chdir(work)
    assert "no tests found" in run("test", status=1)
    Path("tests").mkdir()
    Path("lib").mkdir()
    Path("lib/init.ent").write_text("unique Score: i32\nworld { Score = 41 }\n")
    suite = Path("tests/score_test.ent")
    suite.write_text('''import init
extern proc quit()
test "mutate" {
  assert Score == 41
  Score += 1
  assert Score == 42
}
test "failure" {
  assert Score == 0
  quit()
}
test "skipped" { if false { assert false } }
test "quit" { quit() }
test "still runs" { assert Score == 41 }
''')
    suite.with_suffix(".c").write_text(
        '#include "ent_extern.h"\n#include <stdlib.h>\nvoid ent_quit(void) { exit(0); }\n')
    Path("ignored.ent").write_text('test "ignored" { assert false }')
    names = run("test", "--list", "-I", "lib", "tests", str(suite))
    assert names.splitlines() == [f"{suite}  {name}" for name in
                                  ("mutate", "failure", "skipped", "quit", "still runs")], names
    assert run("test", "--list", "--locations", "--exact", "mutate", "-I", "lib") == (
        f"{suite}:3:1  mutate\n")
    assert "no tests matched" in run("test", "--exact", "Mutate", "-I", "lib", status=1)
    output = run("test", "-I", "lib", status=1)
    assert f"{suite}:9:3: assertion failed" in output and "assert Score == 0" in output, output
    assert "No assertions were executed" in output, output
    assert "status 0 before completing" in output, output
    assert f"PASS  {suite}  still runs" in output and "2 passed, 3 failed" in output, output
    report = Path("test results.jsonl")
    run("test", "-I", "lib", "--literal", '"mutate"', "--literal", '"failure"',
        "--report", str(report), status=1)
    first, second = map(json.loads, report.read_text().splitlines())
    assert first["passed"] and first["literal"] == '"mutate"'
    assert not second["passed"] and second["name"] == "failure"
    assert (second["line"], second["column"]) == (9, 3)
    assert second["message"] == "actual: 41\nexpected: 0"
    assert "no tests matched" in run("test", "-I", "lib", "--filter", "absent", status=1)
    assert "contains tests" in run("build", "ignored.ent", status=1)
    assert "contains tests" in run("run", "ignored.ent", status=1)
    scenario = Path("scenario.ent")
    scenario.write_text('''unique Score: i32
system add(amount: i32) { Score += amount }
system double_score() { Score += Score }
schedule step(amount: i32) { add(amount) double_score() }
test "steps" {
  given { Score = 2 let n = 3 }
  when {
    run add(n)
    let before = Score
    run step(n)
    run double_score
  }
  then {
    assert before == 5
    assert Score == 32
  }
}
test "no setup" {
  when { let actual = Score }
  then { assert actual == 0 }
}
''')
    assert "2 passed, 0 failed" in run("test", str(scenario))
    diagnostics = Path("diagnostics.ent")
    diagnostics.write_text('''extern proc next_value() -> i32
test "once" {
  assert next_value() == 1
  assert next_value() == 2
  assert false && next_value() == 3 || true
  assert next_value() == 3
}
component P { x: f32 } capacity 8
component V { v: f32 } capacity 8
test "lookup" { let e = spawn { P { x: 2.0 } } assert let v = V(e).v }
test "close" { assert near(1.0, 0.5, 0.125) }
test "bad tol" { assert near(0.0, 0.0, -0.5) }
test "bool" { assert true == false }
test "int" { assert -4 == 2 }
test "uint" { assert (255 as u8) == 1 }
test "float" { assert 1.5 > 2.0 }
test "boundary" { assert near(1.0, 0.5, 0.5) }
test "not equal" { assert 4 != 4 }
test "within tolerance" { assert near(1.0, 0.9, 0.2) }
''')
    diagnostics.with_suffix(".c").write_text(
        '#include "ent_extern.h"\nint32_t ent_next_value(void) { static int n; return ++n; }\n')
    output = run("test", str(diagnostics), status=1)
    for detail in [
        "required entity field was unavailable",
        "actual: 1\n  expected: 0.5\n  difference: 0.5\n  tolerance: 0.125",
        "expected a finite nonnegative tolerance, got -0.5",
        "actual: true\n  expected: false",
        "actual: -4\n  expected: 2",
        "actual: 255\n  expected: 1",
        "actual: 1.5\n  expected: > 2",
        "actual: 4\n  expected: != 4",
        "3 passed, 8 failed",
    ]:
        assert detail in output, output
    for code, reason in [
        ('test "a" { assert near(true, 1.0, 0.1) }', "floating-point"),
        ('test "a" { assert let v = Unknown(e).x }', "assert let"),
        ('component P { x: i32 } capacity 8 test "a" { when {} then { '
         'let e = spawn { P { x: 1 } } assert true } }', "read-only"),
        ('component P { x: i32 } capacity 8 test "a" { when {} then { '
         'for p: mut P { p.x = 2 } } }', "read-only"),
        ('unique X: i32 test "a" { when {} then { X = 1 } }', "read-only"),
        ('proc f() -> i32 { 1 } test "a" { when {} then { assert f() == 1 } }', "read-only"),
        ('test "a" { given {} then {} }', "when"),
        ('test "a" { when {} }', "then"),
        ('test "a" { when { assert true } then {} }', "put assertions"),
        ('test "a" { when { run unknown() } then {} }', "unknown system"),
        ('test "a" { when {} then { run unknown() } }', "directly inside"),
        ('system f(n: i32) {} test "a" { when { run f() } then {} }', "takes 1"),
        ('test "a" {} test "a" {}', "duplicate test"),
        ('test "" {}', "nonempty"),
        ('test "bad" { let n = 1 assert n }', "requires a bool"),
        ('main {} test "bad" {}', "cannot declare"),
        ('test "bad" {} world {}', "cannot declare"),
        ('import ignored', "cannot be imported"),
    ]:
        Path("bad.ent").write_text(code)
        output = run("test", "bad.ent", status=1)
        assert reason in output, output
