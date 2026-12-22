"""Line coverage through imports, filters, properties and failure paths."""
import hashlib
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
    result = subprocess.run([sys.executable, driver, "test", *args], text=True, timeout=90,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert result.returncode == status, (args, result.stdout)
    return result.stdout


with tempfile.TemporaryDirectory(prefix="ent line coverage ") as work:
    os.chdir(work)
    os.environ["ENT_CACHE"] = str(Path(work) / "cache")
    source = Path("scoring.ent")
    source.write_text("""fn inc(n: i32) -> i32 {
  let m = n + 1
  m
}
fn other(n: i32) -> i32 {
  n * 2
}
unique Score: i32
system score(n: i32) {
  if n > 0 {
    Score = inc(n)
  } else {
    Score = other(n)
  }
}
""")
    first = Path("positive case_test.ent")
    first.write_text('''import scoring
test "one" {
  when { run score(1) }
  then { assert Score == 2 }
}
''')
    second = Path("other_test.ent")
    second.write_text('''import scoring
generator proc choose() -> i32 {
  let n = any(i32, -5, 0)
  n
}
property "nonpositive" {
  given { let n = choose() }
  when { run score(n) }
  then { assert Score == n * 2 }
}
''')
    report = Path("coverage.json")
    output = run("--coverage-report", report, "--exact", "one", "--report", "tests.jsonl")
    assert "Coverage: 4/6" in output and "scoring.ent:13:1: uncovered" in output, output
    data = json.loads(report.read_text())
    assert data["files"] == [dict(file=str(source.resolve()), missed=[6, 13],
                                  sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                  covered=[2, 3, 10, 11],
                                  branches=[dict(line=10, column=6, true=True, false=False)])], data
    assert (data["branches_covered"], data["branches_total"]) == (1, 2)
    assert "false branch not taken" in output
    assert json.loads(Path("tests.jsonl").read_text())["passed"]
    assert "new file" in run("--coverage-report", report, status=2)
    assert "cannot be combined" in run("--list", "--coverage", status=2)
    output = run("--coverage", "--cases", "2")
    assert "Coverage: 6/6" in output and "Branches: 2/2" in output, output
    first.write_text(first.read_text().replace("Score == 2", "Score == 3"))
    assert "Coverage: 4/6" in run(first, "--coverage", status=1)
    first.write_text('test "plain" { assert true }')
    assert "Coverage: 0/0" in run(first, "--coverage")

    first.write_text('''fn magnitude(n: i32) -> i32 { if n < 0 { -n } else { n } }
unique Points: i32
system add(n: i32) {
  if n > 0 { Points = magnitude(n) }
}
test "one" {
  when { run add(1) }
  then { assert Points == 1 }
}
''')
    output = run(first, "--coverage")
    assert "Coverage: 2/2" in output and "Branches: 2/4" in output, output
    assert "true branch not taken" in output and "false branch not taken" in output, output
