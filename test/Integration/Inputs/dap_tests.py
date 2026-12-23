"""Drive a real compiled program through the editor-facing DAP transport."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

signal.alarm(120)
driver = Path(sys.argv[1]).absolute()
if len(sys.argv) > 2:
    os.environ["ENT_BIN"] = str(Path(shutil.which(sys.argv[2])).parent)
    os.environ["LLVM_PREFIX"] = str(Path(shutil.which(sys.argv[3])).parents[1])


class Client:
    def __init__(self):
        self.p = subprocess.Popen([driver, "dap"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.seq = 0
        self.pending = []
        self.output = ""
        self.request("initialize", adapterID="ent", linesStartAt1=True)
        self.event("initialized")

    def read(self):
        line = self.p.stdout.readline()
        assert line.startswith(b"Content-Length:"), (line, self.output)
        assert self.p.stdout.readline() == b"\r\n"
        msg = json.loads(self.p.stdout.read(int(line.split()[1])))
        if msg.get("event") == "output":
            self.output += msg["body"]["output"]
        return msg

    def request(self, command, **args):
        self.seq += 1
        data = json.dumps(dict(type="request", seq=self.seq, command=command, arguments=args)).encode()
        self.p.stdin.write(f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
        self.p.stdin.flush()
        while True:
            msg = self.read()
            if msg["type"] == "response":
                assert msg["request_seq"] == self.seq and msg["success"], msg
                return msg["body"]
            self.pending.append(msg)

    def event(self, name):
        while True:
            msg = self.pending.pop(0) if self.pending else self.read()
            if msg.get("event") == name:
                return msg["body"]
            assert msg.get("event") != "terminated", (name, self.output)

    def close(self):
        self.request("disconnect")
        self.p.stdin.close()
        assert self.p.wait(timeout=5) == 0


with tempfile.TemporaryDirectory(prefix="ent dap ") as folder:
    main = Path(folder) / "main.ent"
    main.write_text("""component Player { points: i32 } capacity 4
system start() {
  let e = spawn { Player { points: 2 } }
}
proc more(n: i32) -> i32 {
  n + 4
}
system add_points() {
  for p: mut Player {
    let extra = more(p.points)
    p.points += extra
  }
}
schedule setup() { start() }
schedule frame() { add_points() }
main {
  setup()
  frame()
}
""")
    c = Client()
    c.request("launch", program=str(main))
    source = dict(path=str(main))
    c.request("setBreakpoints", source=source, breakpoints=[dict(line=6), dict(line=1)])
    c.request("configurationDone")
    assert c.event("breakpoint")["breakpoint"]["verified"]
    assert not c.event("breakpoint")["breakpoint"]["verified"]
    assert c.event("stopped")["reason"] == "breakpoint"
    frames = c.request("stackTrace", threadId=1)["stackFrames"]
    assert [(f["name"], f["line"]) for f in frames] == [("more", 6), ("add_points", 10), ("main", 18)], frames
    assert c.request("evaluate", frameId=1, expression="n")["result"] == "2"
    assert "points=2" in c.request("evaluate", frameId=2, expression="p")["result"]
    scopes = c.request("scopes", frameId=1)["scopes"]
    world = c.request("variables", variablesReference=scopes[1]["variablesReference"])["variables"]
    assert any(v["name"] == "Live entities" and v["value"] == "1" for v in world), world
    c.request("setBreakpoints", source=source, breakpoints=[])
    c.request("stepOut", threadId=1)
    assert c.event("stopped")["reason"] == "step"
    assert c.request("evaluate", expression="extra")["result"] == "6"
    c.request("next", threadId=1)
    assert c.event("stopped")["description"] == "After schedule"
    c.request("continue", threadId=1)
    assert c.event("exited")["exitCode"] == 0
    c.event("terminated")
    c.close()

    test = Path(folder) / "sample_test.ent"
    test.write_text('test "broken value" {\n  let score = 3\n  assert score == 4\n}\n')
    c = Client()
    c.request("launch", program=str(test), test="broken value")
    c.request("configurationDone")
    assert c.event("stopped")["reason"] == "exception"
    assert c.request("evaluate", expression="score")["result"] == "3"
    c.request("continue", threadId=1)
    assert c.event("exited")["exitCode"] == 1
    assert "actual: 3" in c.output, c.output
    c.close()

    main.write_text(main.read_text().replace("  frame()", "  loop { frame() }"))
    c = Client()
    c.request("launch", program=str(main), stopOnEntry=True)
    c.request("configurationDone")
    assert c.event("stopped")["reason"] == "entry"
    c.request("stepIn", threadId=1)
    assert c.event("stopped")["reason"] == "step"
    c.request("continue", threadId=1)
    c.request("pause", threadId=1)
    assert c.event("stopped")["reason"] == "pause"
    c.close()

# Drive both checked-in editor launch configurations against the same import.
root = Path(__file__).resolve().parents[3]
zed = json.loads((root / ".zed/debug.json").read_text())[1]
vscode = json.loads((root / ".vscode/launch.json").read_text())["configurations"][1]
assert zed["test"] == vscode["test"] and zed["adapter"] == "Ent"
assert zed["program"].replace("$ZED_WORKTREE_ROOT", "${workspaceFolder}") == vscode["program"]
if len(sys.argv) > 2:
    program = zed["program"].replace("$ZED_WORKTREE_ROOT", str(root))
    c = Client()
    c.request("launch", program=program, test=zed["test"])
    c.request("setBreakpoints", source={"path": str(Path(program).with_name("motion.ent"))},
              breakpoints=[dict(line=8)])
    c.request("configurationDone")
    for x in (2, 5):
        assert c.event("stopped")["reason"] == "breakpoint"
        trace = c.request("stackTrace", threadId=1)["stackFrames"]
        assert trace[0]["name"] == "motion.move" and trace[-1]["name"] == "test", trace
        assert f"x={x}" in c.request("evaluate", expression="current")["result"]
        assert c.request("evaluate", expression="dt", frameId=2)["result"] == "0.5"
        c.request("continue", threadId=1)
    assert c.event("exited")["exitCode"] == 0
    c.close()
