"""Check that the driver and editor produce identical, stable source."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

server = Path(shutil.which(sys.argv[1])).absolute()
driver = Path(sys.argv[2]).absolute()
os.environ["ENT_BIN"] = str(server.parent)

raw = """component Position{x:i32,y:i32}capacity 8
fn twice (x:i32) - > i32{x*2}
system move(){
for p:mut Position{
p . x+=twice( p.y )+ -1 // 🐢
p.y max= 2
}
}
world{spawn{Position{x:1,y:2}}}"""
pretty = """component Position { x: i32, y: i32 } capacity 8
fn twice(x: i32) -> i32 { x * 2 }
system move() {
  for p: mut Position {
    p.x += twice(p.y) + -1 // 🐢
    p.y max= 2
  }
}
world { spawn { Position { x: 1, y: 2 } } }
"""


def run(*args, status=0, data=""):
    result = subprocess.run([sys.executable, driver, *args], input=data.encode(),
                            capture_output=True)
    assert result.returncode == status, (args, result.stderr)
    return result.stdout.decode()


def editor(text, expected, spaces=True):
    uri = "test:///format.ent"
    messages = []

    def send(method, params, **extra):
        messages.append(json.dumps(dict(jsonrpc="2.0", method=method, params=params, **extra)))

    send("initialize", {"capabilities": {}}, id=0)
    send("textDocument/didOpen", {"textDocument": {
        "uri": uri, "languageId": "ent", "version": 1, "text": text}})
    send("textDocument/formatting", {"textDocument": {"uri": uri},
         "options": {"tabSize": 2, "insertSpaces": spaces}}, id=1)
    send("shutdown", {}, id=2)
    send("exit", {})
    data = "\n// -----\n".join(messages) + "\n"
    buf = subprocess.check_output([server, "-lit-test"], input=data.encode())
    while buf.strip():
        header, buf = buf.lstrip().split(b"\r\n\r\n", 1)
        size = int(header.split(b":")[1])
        message = json.loads(buf[:size])
        buf = buf[size:]
        if message.get("id") == 1:
            edits = message["result"]

    def offset(pos):
        return sum(len(line.encode("utf-16-le")) // 2 + 1 for line in text.split("\n")[:pos["line"]]) + pos["character"]

    if text == expected:
        assert edits == [], edits
    encoded = text.encode("utf-16-le")
    for edit in reversed(edits):
        start, end = [2 * offset(edit["range"][key]) for key in ("start", "end")]
        encoded = encoded[:start] + edit["newText"].encode("utf-16-le") + encoded[end:]
    assert encoded.decode("utf-16-le") == expected, edits


with tempfile.TemporaryDirectory() as work:
    os.chdir(work)
    main = Path("main.ent")
    main.write_text(raw)
    main.chmod(0o640)
    assert run("fmt", "--check", status=1) == "main.ent\n"
    assert run("fmt", "--stdout") == pretty
    assert main.read_text() == raw
    other = Path("other.ent")
    other.write_text('system bad() { let s = "oops')
    run("fmt", "main.ent", "other.ent", status=1)
    assert main.read_text() == raw
    other.write_text("main{ }")
    run("fmt", "main.ent", "other.ent")
    assert main.read_text() == pretty and other.read_text() == "main {}\n"
    assert main.stat().st_mode & 0o777 == 0o640
    run("fmt", "--check")
    run("check")
    assert run("fmt", "-", data=pretty) == pretty
    assert run("fmt", "-", data='relation (A) - [ R ] - > (B) capacity 8') == (
        "relation (A)-[R]->(B) capacity 8\n")
    assert run("fmt", "-", data="for i in 0 .. 10 { a [i] = - 1 }") == (
        "for i in 0..10 { a[i] = -1 }\n")
    assert run("fmt", "-", data="let max=a[i]-(b+1)") == "let max = a[i] - (b + 1)\n"
    assert run("fmt", "-", data="connect (a) - [R] -> (b) <- [R] - (c)") == (
        "connect (a)-[R]->(b)<-[R]-(c)\n")
    editor(raw, pretty)
    editor(pretty, pretty)
    editor(raw, pretty.replace("  ", "\t"), spaces=False)
    editor("system broken() {", "system broken() {")
    sample = 'system log(){\r\nlet s="🐢 // {x}"+ "a"   \r\n}\r\n\r\n'
    expected = 'system log() {\r\n  let s = "🐢 // {x}" + "a"\r\n}\r\n'
    assert run("fmt", "-", data=sample) == expected
    editor(sample, expected)
