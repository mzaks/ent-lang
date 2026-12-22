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


def run(task, status=0):
    env = dict(os.environ)
    env.update({key: captures[value] for key, value in task.get("env", {}).items()})
    result = subprocess.run([task["shell"]["program"], "-c", task["command"]],
                            env=env, text=True, timeout=60, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    assert result.returncode == status, result.stdout
    return result.stdout


with tempfile.TemporaryDirectory() as work:
    os.chdir(work)
    Path("tools").mkdir()
    Path("tools/ent").symlink_to(root / "tools/ent")
    suite = Path("a case_test.ent").absolute()
    title = r'''"a \"quoted\" $(echo hello) test"'''
    suite.write_text(f'test {title} {{ assert true }}\n'
                     'test "a" { assert false }\n')
    captures = {"$ZED_FILE": str(suite), "$ZED_CUSTOM_ent_test": title}
    single, file, listing, project = tasks
    assert "ent-test" in single["tags"]
    assert "1 passed, 0 failed" in run(single)
    assert f"{suite}:2:12: assertion failed" in run(file, 1)
    assert "a case_test.ent:2:1  a" in run(listing)
    assert "1 passed, 1 failed" in run(project, 1)
    captures["$ZED_CUSTOM_ent_test"] = '"a"'
    assert "0 passed, 1 failed" in run(single, 1)
