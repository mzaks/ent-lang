"""Exercise discovery, failure reporting and isolation in a scratch project."""
import json
import os
from pathlib import Path
import shlex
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
    properties = Path("property cases.ent")
    properties.write_text('''unique Count: i32
test "plain" { assert true }
property "world is reset" {
  given {
    let n = any(i32, -20, 20)
    let k = any(i32, n, 20)
    let big = any(i64, -9000000000000000000, 9000000000000000000)
    let x = any(f64, -2.0, 5.0)
    let same = any(i32, n, n)
  }
  when { Count += 1 }
  then {
    assert Count == 1
    assert k >= n && k <= 20
    assert x >= -2.0 && x <= 5.0
    assert same == n
  }
}
property "counterexample" {
  given {
    let n = any(i32, -10, 10)
    let weight = any(f32, 0.0, 1.0)
    let flag = any(bool)
  }
  when {}
  then { assert weight == 0.0 || weight == 1.0 }
}
property "bounds" {
  given { let n = any(i32, 10, 5) }
  when {}
  then { assert true }
}
''')
    assert "plain" not in run("test", "--properties-only", "--list", str(properties))
    output = run("test", "--cases", "10", "--seed", "42", str(properties), status=1)
    assert "world is reset  (10 cases, seed 42)" in output, output
    assert "seed: 42, case: 4" in output, output
    assert "invalid generator bounds" in output and "2 passed, 2 failed" in output, output
    replay = shlex.split(output.split("  replay: ", 1)[1].splitlines()[0])
    repeated = run(*replay[1:], status=1)
    assert repeated.split("0 passed,")[0] in output, repeated
    assert "0 passed, 1 failed" in repeated
    run("test", "--seed", "42", "--case", "10", "--exact", "counterexample",
        "--report", "replay.jsonl", str(properties), status=1)
    failure = json.loads(Path("replay.jsonl").read_text())
    assert failure["seed"] == 42 and failure["case"] == 10
    assert dict(failure["inputs"]) == {"n": "-4", "weight": "0.915123641", "flag": "false"}
    assert dict(failure["shrunk_inputs"]) == {"n": "0", "weight": "1.40129846e-45",
                                              "flag": "false"}
    assert 0 < failure["reductions"] <= failure["shrink_attempts"] <= 256
    assert "--no-shrink" in failure["message"]
    assert "cannot be negative" in run("test", "--shrink-limit", "-1", status=2)

    # A smaller candidate that fails a different assertion must be discarded.
    # The dependent input tracks n, even as the earlier draw shrinks.
    shrinking = Path("shrinking.ent")
    shrinking.write_text('''property "threshold" {
  given {
    let n = any(i32, -100, 100)
    let m = any(i32, n, n)
    let b = any(bool)
  }
  when {}
  then {
    assert n != 0
    assert m < 7
  }
}
property "negative" {
  given { let n = any(i64, -9000000000000000000, -3) }
  when {}
  then { assert n > -15 }
}
property "real" {
  given {
    let x = any(f32, 0.0, 100.0)
    let y = any(f64, -100.0, 100.0)
  }
  when {}
  then { assert x < 3.5 || y < 1.25 }
}
''')
    output = run("test", "--seed", "23", "--case", "2", "--report", "small.jsonl",
                 str(shrinking), status=1)
    threshold, passed_case, real = map(json.loads, Path("small.jsonl").read_text().splitlines())
    assert passed_case["passed"]
    assert threshold["line"] == 10 and threshold["column"] == 5
    assert dict(threshold["shrunk_inputs"]) == {"n": "7", "m": "7", "b": "false"}
    assert "actual: 7\nexpected: < 7" in threshold["message"]
    assert "actual: 100" in threshold["original_message"]
    assert dict(real["shrunk_inputs"]) == {"x": "3.5", "y": "1.25"}
    original = shlex.split(output.split("  original: ", 1)[1].splitlines()[0])
    unshrunk = run(*original[1:], status=1)
    assert "actual: 100" in unshrunk and "reduced inputs" not in unshrunk
    run("test", "--seed", "23", "--case", "1", "--report", "negative.jsonl",
        "--exact", "negative", str(shrinking), status=1)
    negative = json.loads(Path("negative.jsonl").read_text())
    assert dict(negative["shrunk_inputs"]) == {"n": "-15"}
    run("test", "--seed", "23", "--case", "2", "--report", "limit.jsonl",
        "--exact", "threshold", "--shrink-limit", "1", str(shrinking), status=1)
    limited = json.loads(Path("limit.jsonl").read_text())
    assert limited["shrink_attempts"] == 1 and limited["reductions"] == 0
    assert limited["inputs"] == limited["shrunk_inputs"]
    assert "requires --seed" in run("test", "--case", "3", status=2)
    assert "positive" in run("test", "--cases", "0", status=2)
    assert "unsigned" in run("test", "--seed", "-1", status=2)
    graph = Path("population.ent")
    graph.write_text('''component Node { value: i32 } capacity 12
tag Enabled capacity 12
relation (Node)-[Link]->(Node) capacity 12

generator proc value() -> i32 {
  let weight = any(i32, 1, 100)
  weight
}

generator proc add_node(nodes: mut Node, enabled: mut Enabled) -> entity {
  let n = value()
  let on = any(bool)
  if on {
    spawn { Node { value: n }, Enabled }
  } else {
    spawn { Node { value: n } }
  }
}

property "generated graph" {
  given {
    let count = any(i32, 0, 8)
    let a = add_node(Node, Enabled)
    let b = add_node(Node, Enabled)
    for i in 0..count {
      let child = add_node(Node, Enabled)
      let parent = any(entity, a, b)
      connect (child)-[Link]->(parent)
    }
    let marker = any(i32, 19, 20)
  }
  when {}
  then {
    let total = for p: Node { assert p.value >= 1 }
    assert marker >= 19
    assert total < 5
  }
}
property "only generator calls" {
  given { let a = value() }
  when {}
  then { assert a >= 1 }
}
''')
    output = run("test", "--seed", "23", "--cases", "5", "--report", "nodes.jsonl",
                 str(graph), status=1)
    reduced, other = map(json.loads, Path("nodes.jsonl").read_text().splitlines())
    assert other["passed"] and other["cases"] == 5
    assert reduced["case"] == 2 and "actual: 5" in reduced["message"], output
    small = dict(reduced["shrunk_inputs"])
    assert small["count"] == "3" and small["marker"] == "19"
    assert small["weight[4]"] == "1" and small["on[4]"] == "false"
    assert small["parent.index[2]"] == "0" and "parent.index[3]" not in small
    assert dict(reduced["inputs"])["parent.index[7]"] == "1"
    assert len(small) == 15
    setup = 'generator proc choose() -> i32 { let n = any(i32, 1, 3) n } '
    for code, reason in [
        (setup + 'test "a" { let n = choose() }', "call a generator proc only"),
        (setup + 'system bad() { let n = choose() }', "call a generator proc only"),
        (setup + 'property "a" { given { let n = choose() } when { let m = choose() } '
         'then { assert true } }', "call a generator proc only"),
        ('generator proc none_here() -> i32 { 4 }', "needs a generated input"),
        ('generator proc bad() -> i32 { bad() }', "cannot call itself"),
        ('property "a" { given { let e = any(entity, none) } when {} then {} }',
         "at least two entity choices"),
        ('property "a" { when {} then {} }', "starts with 'given'"),
        ('property "a" { given {} when {} then {} }', "generated input"),
        ('test "a" { let n = any(i32, 1, 2) }', "top-level let"),
        ('property "a" { given { let n = any(text) } when {} then {} }', "supports bool"),
        ('property "a" { given { if true { let x = any(bool) } } when {} then {} }',
         "top-level let"),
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
