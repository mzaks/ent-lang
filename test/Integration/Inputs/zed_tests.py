"""Exercise the actual Zed task commands with captured titles and paths."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[3]
tasks = json.loads((root / "editors/zed/languages/ent/tasks.json").read_text())
os.environ["ENT_BIN"] = str(Path(shutil.which(sys.argv[1])).parent)
os.environ["LLVM_PREFIX"] = str(Path(shutil.which(sys.argv[2])).parents[1])


def run(task, status=0, commands=""):
    env = dict(os.environ)
    env.update({key: captures[value] for key, value in task.get("env", {}).items()})
    result = subprocess.run([task["shell"]["program"], "-c", task["command"]],
                            env=env, input=commands, text=True, timeout=60, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    assert result.returncode == status, result.stdout
    return result.stdout


with tempfile.TemporaryDirectory() as work:
    os.chdir(work)
    os.environ["ENT_CACHE"] = str(Path(work) / "cache")
    Path("tools").mkdir()
    Path("tools/ent").symlink_to(root / "tools/ent")
    suite = Path("a case_test.ent").absolute()
    title = r'''"a \"quoted\" $(echo hello) test"'''
    suite.write_text(f'test {title} {{ assert true }}\n'
                     'test "a" { assert false }\n')
    captures = {"$ZED_FILE": str(suite), "$ZED_CUSTOM_ent_test": title}
    (single, file, listing, project, replay, preview, mutate, mutate_project,
     coverage, all_coverage, clear, debug, step, debug_replay, program, debug_program, to_cursor) = tasks
    assert program["tags"] == ["ent-main"]
    hello = Path("hello $(echo world).ent").absolute()
    shutil.copyfile(root / "examples/hello.ent", hello)
    captures["$ZED_FILE"] = str(hello)
    assert run(program).count("hello from frame") == 5
    assert debug_program["tags"] == ["ent-main"]
    paused = run(debug_program, commands="world\nn\nworld\nq\n")
    assert "Before schedule" in paused and "After schedule" in paused, paused
    assert "clock.Time.frame = 1" in paused and paused.count("hello from frame") == 1, paused
    captures["$ZED_ROW"] = "14"
    stopped = run(to_cursor, commands="locals\nq\n")
    assert "Hit breakpoint 1" in stopped and "late  bool" in stopped, stopped
    assert "Before schedule" not in stopped and "hello from frame 1" not in stopped, stopped
    captures["$ZED_FILE"] = str(suite)
    assert "ent-test" in single["tags"]
    assert "1 passed, 0 failed" in run(single)
    assert "Passed check" in run(step, commands="where\nc\n")
    assert f"{suite}:2:12: assertion failed" in run(file, 1)
    assert "a case_test.ent:2:1  a" in run(listing)
    assert "1 passed, 1 failed" in run(project, 1)
    captures["$ZED_CUSTOM_ent_test"] = '"a"'
    assert "0 passed, 1 failed" in run(single, 1)
    assert "Failed check" in run(debug, 1, "world\nc\n")

    suite.write_text("""generator proc choose() -> i32 {
  let n = any(i32, 0, 100)
  n
}
property "threshold" {
  given { let n = choose() }
  when {}
  then { assert n < 7 }
}
test "threshold extra" { assert true }
""")
    captures["$ZED_CUSTOM_ent_test"] = '"threshold"'
    assert "ent-property" in single["tags"] and "ent-property" in replay["tags"]
    assert "no saved failure" in run(replay, 1)
    failure = run(single, 1)
    assert "case: 2" in failure and "actual: 7" in failure and "0 passed, 1 failed" in failure
    assert run(replay, 1) == failure
    paused = run(debug_replay, 1, "inputs\nprint n\nc\n")
    assert "n  i32  100" in paused, paused
    assert paused.count("Failed check") == 1 and "int 100 0 100" in paused, paused
    suite.write_text(suite.read_text().replace("n < 7", "n <= 100"))
    assert "1 passed, 0 failed" in run(replay)

    suite.write_text('fn qualifies(n: i32) -> bool { n >= 10 }\n'
                     'test "above" { assert qualifies(11) }\n')
    assert ">= -> >" in run(preview)
    output = run(mutate, 1)
    assert f"{suite}:1:" in output and "SURVIVED  >= -> >" in output, output
    suite.write_text(suite.read_text() + 'test "at minimum" { assert qualifies(10) }\n')
    assert "1 killed, 0 survived" in run(mutate_project)

    suite.write_text('fn unused(n: i32) -> i32 { n + 2 }\n' + suite.read_text())
    for task in (coverage, all_coverage):
        assert "Coverage: 1/2" in run(task)
        assert len(list(Path("cache/coverage").glob("*.json"))) == 1
        run(clear)
        assert not list(Path("cache/coverage").glob("*.json"))
