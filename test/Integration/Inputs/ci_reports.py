"""CI thresholds and JUnit results for native tests and properties."""
import xml.etree.ElementTree as xml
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
    result = subprocess.run([sys.executable, driver, *args], text=True, timeout=90,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert result.returncode == status, (args, result.stdout)
    return result.stdout


with tempfile.TemporaryDirectory(prefix="ent ci ") as work:
    os.chdir(work)
    suite = Path("score_test.ent")
    suite.write_text('''fn eligible(n: i32) -> bool { n >= 10 }
fn choice(n: i32) -> i32 { if n > 0 { 1 } else { 0 } }
fn unused(n: i32) -> i32 { n + 1 }
test "checks & <boundary>" {
  assert eligible(10)
  assert choice(1) == 1
}
''')
    run("test", "--report-junit", "ok.xml", "--min-coverage", "66.66",
        "--min-branch-coverage", "50")
    root = xml.parse("ok.xml").getroot()
    assert root.get("name") == "ent-lang"
    assert root.get("tests") == "1" and root.get("failures") == "0"
    assert root.find("testcase").get("name") == "checks & <boundary>"
    run("test", "--report-junit", "ok.xml", status=2)
    run("test", "--report-junit", "same", "--report", "same", status=2)
    output = run("test", "--min-coverage", "66.67", "--min-branch-coverage", "50.1", status=1)
    assert "Line coverage: 2/3 below" in output and "Branch coverage: 1/2 below" in output
    for bad in ["-1", "101", "NaN", "inf"]:
        run("test", "--min-coverage", bad, status=2)
        run("mutate", "--min-score", bad, status=2)
    run("mutate", "--min-score", "33.33")
    run("mutate", "--min-score", "33.34", status=1)
    suite.write_text('''property "fails" {
  given { let n = any(i32, 0, 100) }
  when {}
  then { assert n < 7 }
}
''')
    run("test", "--seed", "42", "--cases", "2", "--report-junit", "failed.xml",
        "--report", "tests.jsonl", "--min-coverage", "0", status=1)
    failure = xml.parse("failed.xml").find("testcase/failure")
    assert "case: 2" in failure.text and "actual: 7" in failure.text
    assert not json.loads(Path("tests.jsonl").read_text())["passed"]
    suite.write_text("invalid declaration")
    run("test", "--report-junit", "error.xml", status=1)
    assert xml.parse("error.xml").find("testcase/error") is not None
