"""Drive the native test inspector through its terminal protocol."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

driver = Path(sys.argv[1]).absolute()
os.environ["ENT_BIN"] = str(Path(shutil.which(sys.argv[2])).parent)
os.environ["LLVM_PREFIX"] = str(Path(shutil.which(sys.argv[3])).parents[1])


def run(*args, commands="", status=0):
    result = subprocess.run([sys.executable, driver, "test", *args],
                            input=commands, text=True, timeout=90,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert result.returncode == status, result.stdout
    return result.stdout


with tempfile.TemporaryDirectory(prefix="ent debug ") as work:
    os.chdir(work)
    motion = ("--filter", "two half steps",
              driver.parent.parent / "examples/testing/motion_test.ent")
    assert "serial test run" in run("--parallel", "--debug", *motion, status=2)
    assert "ent> " not in run("--debug", *motion)
    steps = run("--step", *motion, commands="world\nentities Position\nn\nentity #0\nn\nn\nentity 0\nn\nn\nc\n")
    for event in ("Before run", "After run", "Passed check"):
        assert steps.count(event) == 2, steps
    positions = [steps.index(f"motion.Position x={x}") for x in (2, 5, 8)]
    assert positions == sorted(positions) and "for_count" not in steps, steps

    suite = Path("players_test.ent")
    suite.write_text("""component Player { points: i32, ready: bool } capacity 32
tag Active capacity 32
unique Score: i32
test "failure" {
  Score = 29
""" + "".join(f"  let p{i} = spawn {{ Player {{ points: {i}, ready: true }}, Active }}\n"
              for i in range(21)) + """  assert Score == 30
}
test "another failure" {
  assert false
}
""")
    failed = run("--debug", suite, status=1,
                 commands="world\nentities Active\nmore\nentity -1\nentity 10000\nq\n")
    for detail in ("Failed check", "actual: 29", "expected: 30", "Score = 29",
                   "Live entities: 21", "Type more", "#20  Player points=20 ready=true",
                   "Usage: entity ID", "No matching live entity.", "0 passed, 2 failed"):
        assert detail in failed, failed
    assert failed.count("Failed check") == 1, failed
    normal = run(suite, status=1)
    assert "ent> " not in normal and "0 passed, 2 failed" in normal, normal
