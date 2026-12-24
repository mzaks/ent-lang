"""Exercise mutation discovery, shared modules and baseline failures."""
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
    result = subprocess.run([sys.executable, driver, *args], text=True, timeout=180,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert result.returncode == status, (args, result.stdout)
    return result.stdout


with tempfile.TemporaryDirectory(prefix="ent mutations ") as work:
    os.chdir(work)
    source = Path("score.ent")
    original = """fn qualifies(n: i32) -> bool { n >= 10 }
fn double(n: i32) -> i32 { n * 2 }
"""
    source.write_text(original)
    weak = Path("a_test.ent")
    weak.write_text('''import score
test "above" { assert qualifies(11) }
''')
    strong = Path("b_test.ent")
    strong.write_text('''import score
generator proc choose() -> i32 {
  let n = any(i32, 0, 10)
  n + 0
}
property "boundary" {
  given { let n = choose() }
  when {}
  then { assert qualifies(n) == (n >= 10) }
}
''')
    listing = run("mutate", "--list")
    assert len(listing.splitlines()) == 2, listing
    assert ">= -> >" in listing and "* -> +" in listing, listing
    report = Path("mutation results.jsonl")
    output = run("mutate", "--cases", "2", "--source", source, "--report", report, status=1)
    killed, survivor, summary = map(json.loads, report.read_text().splitlines())
    assert killed["test"] == "boundary" and killed["case"] == 2
    assert survivor["file"] == str(source.resolve()) and survivor["line"] == 2
    assert survivor["before"] == "*" and survivor["outcome"] == "SURVIVED"
    assert summary["counts"] == {"KILLED": 1, "SURVIVED": 1, "TIMEOUT": 0}
    assert summary["seed"] == "42" and summary["type"] == "summary"
    assert "File exists" in run("mutate", "--report", report, status=2)
    assert "boundary (case 2, seed 42)" in output, output
    assert "Coverage selected 3 of 6" in output, output
    assert "SURVIVED  score.ent:2:" in output and "* -> +  (uncovered)" in output, output
    assert "1 killed, 1 survived, 0 timed out" in output, output
    rebuilt = Path("rebuilt.jsonl")
    run("mutate", "--cases", "2", "--source", source, "--rebuild", "--report", rebuilt, status=1)
    assert report.read_bytes() == rebuilt.read_bytes()
    assert source.read_text() == original
    weak.write_text('import score\ntest "wrong" { assert qualifies(9) }\n')
    output = run("mutate", weak, "--limit", "1", status=1)
    assert "baseline failed" in output and "wrong" in output, output
    assert "Testing 1 mutations" not in output

    # Files without tests, that do not parse or whose C does not compile are
    # said, and the others are gone on with.
    mixed = Path("mixed")
    mixed.mkdir()
    (mixed / "a_empty_test.ent").write_text("")
    (mixed / "b_broken_test.ent").write_text('test "x" { assert 1 == ')
    (mixed / "c_native_test.ent").write_text(
        'extern proc lost()\nfn less(n: i32) -> bool { n < 3 }\n'
        'test "native" { lost() assert less(1) }\n')
    (mixed / "c_native_test.c").write_text("this is not C\n")
    (mixed / "d_good_test.ent").write_text(
        'fn twice(n: i32) -> i32 { n * 2 }\ntest "good" { assert twice(3) == 6 }\n')
    for flags in ([], ["--rebuild"]):
        report = Path(f"mixed{len(flags)}.jsonl")
        output = run("mutate", "--report", report, *flags, mixed, status=1)
        for name in ("a_empty", "b_broken", "c_native"):
            assert f"ERROR mixed/{name}_test.ent" in output, output
        assert "1 killed, 0 survived, 0 timed out, 3 file errors" in output, output
        assert "Mutation score: 100.00%" in output, output
        assert json.loads(report.read_text().splitlines()[-1])["file_errors"] == 3
    output = run("mutate", "--list", mixed, status=1)
    assert "d_good_test.ent:1:" in output and "2 file errors" not in output, output
    output = run("mutate", mixed / "a_empty_test.ent", status=1)
    assert "no test declarations" in output and "mutation sites" not in output, output

    # (The baseline has the same limit, and on a busy machine a new program
    # may take over a second to start.)
    slow = Path("slow_test.ent")
    slow.write_text('''extern proc pause_test()
fn ready(n: i32) -> bool { n == 1 }
test "slow mutant" {
  if ready(0) { pause_test() }
  assert true
}
''')
    slow.with_suffix(".c").write_text(
        '#include "ent_extern.h"\n#include <unistd.h>\nvoid ent_pause_test(void) { sleep(60); }\n')
    output = run("mutate", "--timeout", "5", slow, status=1)
    assert "TIMEOUT  slow_test.ent:" in output, output
    assert "0 killed, 0 survived, 1 timed out" in output, output

    # A clean early exit must not inherit the baseline's completion record.
    early = Path("early_test.ent")
    early.write_text('''extern proc quit()
fn ready(n: i32) -> bool { n == 1 }
test "early exit" {
  if ready(0) { quit() }
  assert true
}
''')
    early.with_suffix(".c").write_text(
        '#include "ent_extern.h"\n#include <stdlib.h>\nvoid ent_quit(void) { exit(0); }\n')
    output = run("mutate", early)
    assert "before completing the test" in output and "1 killed" in output, output

    # Only the upper-bound trial reaches the selected comparison. Log
    # actual process visits so an accidental full rerun cannot pass.
    conditional = Path("conditional_test.ent")
    conditional.write_text('''extern proc visit()
fn qualifies(n: i32) -> bool { n >= 10 }
property "only at the upper bound" {
  given { let n = any(i32, 0, 10) }
  when { visit() }
  then {
    if n == 10 { assert qualifies(n) }
    assert true
  }
}
''')
    conditional.with_suffix(".c").write_text(
        '#include "ent_extern.h"\n#include <stdio.h>\n'
        'void ent_visit(void) { FILE *f = fopen("visits", "a"); fputc(65, f); fclose(f); }\n')
    visits = Path("visits")
    output = run("mutate", "--cases", "2", "--report", "guided.jsonl", conditional)
    assert "Coverage selected 1 of 2" in output and "case 2, seed 42" in output, output
    assert visits.read_text() == "AAA"
    visits.write_text("")
    run("mutate", "--cases", "2", "--no-coverage", "--report", "full.jsonl", conditional)
    assert visits.read_text() == "AAAA"
    assert Path("guided.jsonl").read_bytes() == Path("full.jsonl").read_bytes()
