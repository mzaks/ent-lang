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
        capabilities = self.request("initialize", adapterID="ent", linesStartAt1=True)
        assert capabilities["supportsConditionalBreakpoints"]
        self.event("initialized")

    def read(self):
        line = self.p.stdout.readline()
        assert line.startswith(b"Content-Length:"), (line, self.output)
        assert self.p.stdout.readline() == b"\r\n"
        msg = json.loads(self.p.stdout.read(int(line.split()[1])))
        if msg.get("event") == "output":
            self.output += msg["body"]["output"]
        return msg

    def request(self, command, *, success=True, **args):
        self.seq += 1
        data = json.dumps(dict(type="request", seq=self.seq, command=command, arguments=args)).encode()
        self.p.stdin.write(f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
        self.p.stdin.flush()
        while True:
            msg = self.read()
            if msg["type"] == "response":
                assert msg["request_seq"] == self.seq and msg["success"] == success, msg
                return msg["body"] if success else msg["message"]
            self.pending.append(msg)

    def event(self, name):
        while True:
            msg = self.pending.pop(0) if self.pending else self.read()
            if msg.get("event") == name:
                return msg["body"]
            assert msg.get("event") not in ("stopped", "terminated"), (name, msg, self.output)

    def children(self, item):
        assert item["variablesReference"] > 0, item
        result = self.request("variables", variablesReference=item["variablesReference"])
        return {v["name"]: v for v in result["variables"]}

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
    players = c.children(scopes[1])["Player"]
    player = c.children(players)["#0"]
    points = c.children(c.children(player)["Player"])["points"]
    assert points["type"] == "i32" and points["value"] == "2", points
    assert c.request("evaluate", frameId=2, expression="p.points")["result"] == "2"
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

    # A rejected call-site condition must not eat a Step Over or turn it
    # into Step Into. An invalid expression must stay unverified.
    c = Client()
    c.request("launch", program=str(main))
    points = c.request("setBreakpoints", source=source, breakpoints=[
        dict(line=10, condition="current == #0 && (p.points == 2 || missing)"),
        dict(line=6, condition="n < -1"),
        dict(line=11, condition="!true"),
        dict(line=10, condition="p.points >"),
        dict(line=10, condition="more(2) == 6"),
    ])["breakpoints"]
    for point in points[3:]:
        assert not point["verified"] and "Expected" in point["message"], point
    c.request("configurationDone")
    assert c.event("stopped")["hitBreakpointIds"] == [points[0]["id"]]
    c.request("next", threadId=1)
    assert c.event("stopped")["reason"] == "step"
    assert c.request("evaluate", expression="extra")["result"] == "6"
    c.request("continue", threadId=1)
    assert c.event("exited")["exitCode"] == 0
    c.close()

    c = Client()
    c.request("launch", program=str(main))
    c.request("setBreakpoints", source=source, breakpoints=[dict(line=10, condition="p.missing > 3")])
    c.request("configurationDone")
    error = c.event("stopped")
    assert "condition" in error["description"] and "No matching" in error["description"], error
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

    # A program that stops itself: the entity whose rule does not hold.
    ruled = Path(folder) / "ruled.ent"
    ruled.write_text("""component Box { n: i32, load: i32 } capacity 8
system make() { for i in 1..4 { spawn { Box { n: i, load: i * 2 } } } }
system rule() {
  for b: Box { assert b.load < 5 }
}
schedule all() { make() rule() }
main { all() }
""")
    c = Client()
    c.request("launch", program=str(ruled))
    c.request("configurationDone")
    assert c.event("stopped")["reason"] == "exception"
    top = c.request("stackTrace", threadId=1)["stackFrames"][0]
    assert top["line"] == 4 and top["source"]["path"] == str(ruled), top
    assert c.request("evaluate", expression="b.n")["result"] == "3"
    c.request("continue", threadId=1)
    assert c.event("exited")["exitCode"] == 3
    c.close()

    # Multiple entities reach the same statement. Only the matching one
    # should interrupt the editor, including when a literal rounds to f32.
    query = Path(folder) / "query_test.ent"
    query.write_text("""component Body { x: f32, active: bool } capacity 8
system move() {
  for body: mut Body {
    body.x += 1.0
  }
}
test "match one" {
  given {
    spawn { Body { x: 0.1, active: false } }
    spawn { Body { x: 0.1, active: true } }
    spawn { Body { x: 0.2, active: true } }
  }
  when { run move() }
  then { assert true }
}
""")
    c = Client()
    c.request("launch", program=str(query), test="match one")
    c.request("setBreakpoints", source=dict(path=str(query)), breakpoints=[
        dict(line=4, condition="body.active && body.x == 0.1")])
    c.request("configurationDone")
    assert c.event("stopped")["reason"] == "breakpoint"
    assert c.request("evaluate", expression="body.active")["result"] == "true"
    assert 0.09 < float(c.request("evaluate", expression="body.x")["result"]) < 0.11
    c.request("continue", threadId=1)
    assert c.event("exited")["exitCode"] == 0
    c.close()

    links = Path(folder) / "links_test.ent"
    links.write_text("""component Aim { target: entity } capacity 8
component Life { hp: i32 } capacity 8
system retire() {
  for e, l: Life {
    e.destroy()
  }
}
test "links" {
  given {
    let actor = spawn { Life { hp: 42 } }
    let link = spawn { Aim { target: actor } }
    let empty = spawn { Aim { target: none } }
  }
  when { run retire() }
  then { assert true }
}
""")
    c = Client()
    c.request("launch", program=str(links), test="links")
    c.request("setBreakpoints", source=dict(path=str(links)), breakpoints=[
        dict(line=14, condition="Aim(empty).target == none && Life(Aim(link).target).hp >= 42")])
    c.request("configurationDone")
    assert c.event("stopped")["reason"] == "breakpoint"
    target = c.request("evaluate", expression="Aim(link).target")
    hp = c.children(c.children(target)["Life"])["hp"]
    assert hp["value"] == "42" and hp["evaluateName"] == "Life(Aim(link).target).hp", hp
    assert c.request("evaluate", expression=hp["evaluateName"])["result"] == "42"
    nobody = c.request("evaluate", expression="Aim(empty).target")
    assert nobody["result"] == "none" and nobody["variablesReference"] == 0
    c.request("next", threadId=1)
    assert c.event("stopped")["description"] == "After run"
    assert "expired" in c.request("variables", success=False, variablesReference=target["variablesReference"])
    dead = c.request("evaluate", expression="Aim(link).target")
    assert c.children(dead)["Status"]["value"] == "No longer live"
    c.request("evaluate", success=False, expression=hp["evaluateName"])
    c.close()

    scene = Path(folder) / "scene_test.ent"
    scene.write_text("""component Card { title: text[32], visible: bool } capacity 32
tag Selected capacity 32
test "browse" {
""" + "".join(f'  let card{i} = spawn {{ Card {{ title: "card {i} = value", visible: true }}, Selected }}\n'
              for i in range(21)) + "  assert false\n}\n")
    c = Client()
    c.request("launch", program=str(scene), test="browse")
    c.request("configurationDone")
    assert c.event("stopped")["reason"] == "exception"
    scopes = c.request("scopes", frameId=1)["scopes"]
    group = c.children(scopes[1])["Card, Selected"]
    pages = c.children(group)
    assert len(c.children(pages["[0..19]"])) == 20
    last = c.children(pages["[20..20]"])["#20"]
    parts = c.children(last)
    assert parts["Selected"]["value"] == "tag"
    fields = c.children(parts["Card"])
    assert fields["title"]["value"] == '"card 20 = value"' and fields["title"]["type"] == "text[32]"
    assert fields["visible"]["value"] == "true" and fields["visible"]["type"] == "bool"
    assert c.request("evaluate", expression="Card(card20).title")["result"] == '"card 20 = value"'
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
        current = c.request("evaluate", expression="current")
        pos = c.children(current)["motion.Position"]
        assert c.children(pos)["x"]["value"] == str(x)
        assert c.request("evaluate", expression="p.x")["result"] == str(x)
        assert c.request("evaluate", expression="v.dx")["result"] == "6"
        assert c.request("evaluate", expression="Position(ball).x", frameId=2)["result"] == str(x)
        assert c.request("evaluate", expression="dt", frameId=2)["result"] == "0.5"
        c.request("continue", threadId=1)
    assert c.event("exited")["exitCode"] == 0
    c.close()


    c = Client()
    c.request("launch", program=program, test=zed["test"])
    c.request("setBreakpoints", source={"path": str(Path(program).with_name("motion.ent"))},
              breakpoints=[dict(line=8, condition="p.x > 3 && v.dx > 0 && dt == 0.5")])
    c.request("configurationDone")
    assert c.event("stopped")["reason"] == "breakpoint"
    assert c.request("evaluate", expression="p.x")["result"] == "5"
    c.request("continue", threadId=1)
    assert c.event("exited")["exitCode"] == 0
    c.close()
