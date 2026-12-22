"""Exercise the actual watch process through failures, repairs and discovery."""
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

driver = Path(sys.argv[1]).absolute()
os.environ["ENT_BIN"] = str(Path(shutil.which(sys.argv[2])).parent)
os.environ["LLVM_PREFIX"] = str(Path(shutil.which(sys.argv[3])).parents[1])

with tempfile.TemporaryDirectory(prefix="ent watch ") as work:
    os.chdir(work)
    log = Path("output")
    module = Path("numbers.ent")
    first = Path("first_test.ent")
    other = Path("other_test.ent")
    source = "fn value() -> i32 { 1 }\n"
    module.write_text(source)
    first.write_text('import numbers\ntest "first" { assert value() == 1 }\n')
    other.write_text('test "other" { assert true }\n')
    # lit workers may ignore SIGINT. An ignored disposition survives exec,
    # unlike the default a foreground command receives from a terminal.
    previous = signal.signal(signal.SIGINT, signal.SIG_DFL)
    try:
        with log.open("w") as stream:
            process = subprocess.Popen([sys.executable, driver, "test", "--watch"],
                                       stdout=stream, stderr=subprocess.STDOUT)
    finally:
        signal.signal(signal.SIGINT, previous)
    offset = 0

    def cycle():
        global offset
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            text = log.read_text()
            if "Watching for changes" in text[offset:]:
                result, offset = text[offset:], len(text)
                return result
            assert process.poll() is None, text
            time.sleep(0.1)
        raise AssertionError(log.read_text())

    try:
        assert "2 passed" in cycle()
        module.write_text("fn value() -> i32 { 2 }\n")
        result = cycle()
        assert "1 failed" in result and "other_test" not in result, result
        module.write_text("fn value() -> i32 {\n")
        assert "ERROR first_test.ent" in cycle()
        module.write_text(source)
        assert "1 passed" in cycle()
        Path("added_test.ent").write_text('test "new" { assert true }\n')
        result = cycle()
        assert "added_test.ent" in result and "1 passed" in result, result
        first.write_text('test "replaced" { assert false }\n')
        assert "replaced" in cycle()
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise
    assert process.returncode == 0
