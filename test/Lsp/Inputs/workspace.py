"""Workspace navigation uses declaration identities and current editor buffers."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

model = """component Position { x: f32, y: f32 } capacity 8
component Other { x: f32 } capacity 8
"""
game = """import model
prefab origin() { Position { x: 0.0, y: 0.0 } }
system move() {
  for p: mut model::Position { p.x += 1.0 }
}
system report() {
  for p: Position, other: Other { let x = p.x + other.x }
}
schedule tick() { move() report() }
archetype Pair { Position, Other } capacity 8
"""
extra = """import model
system inspect() { for item: Position { let value = item.x } }
"""
tags = """component Body { x: f32 } capacity 8
tag Ready
system mark() { for e, b: Body without Ready { e.add(Ready) } }
system clear() { for e, b: Body with Ready { e.remove(Ready) } }
"""
messages = []


def send(method, params, **kwargs):
    messages.append(json.dumps(dict(jsonrpc="2.0", method=method, params=params, **kwargs)))


def ask(key, method, uri, line, col, **kwargs):
    send("textDocument/" + method, dict(textDocument=dict(uri=uri),
         position=dict(line=line, character=col), **kwargs), id=key)


with tempfile.TemporaryDirectory() as folder:
    root = Path(folder).resolve()
    for file, text in [("model.ent", model), ("game.ent", game), ("extra.ent", extra),
                       ("unrelated.ent", model), ("build/hidden.ent", model)]:
        path = root / file
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
    m, g, e = [(root / f).as_uri() for f in ("model.ent", "game.ent", "extra.ent")]
    send("initialize", dict(rootUri=root.as_uri(), capabilities={}), id=0)
    for uri, text in [(m, "// unsaved\n" + model), (g, game + "// p.x\n")]:
        send("textDocument/didOpen", dict(textDocument=dict(
            uri=uri, languageId="ent", version=1, text=text)))
    send("workspace/symbol", dict(query="position.x"), id=1)
    ask(2, "references", m, 1, 21, context=dict(includeDeclaration=False))
    ask(3, "rename", g, 3, 33, newName="distance")
    ask(4, "rename", m, 1, 11, newName="Point")
    ask(5, "rename", m, 1, 21, newName="y")
    ask(6, "hover", m, 1, 21)
    ask(7, "implementation", m, 1, 11)
    ask(8, "references", g, 3, 6, context=dict(includeDeclaration=False))
    ask(9, "hover", g, 2, 8)
    ask(10, "implementation", g, 2, 8)
    ask(11, "references", g, 3, 21, context=dict(includeDeclaration=True))
    ask(12, "rename", g, 2, 8, newName="advance")
    t = (root / "tags.ent").as_uri()
    send("textDocument/didOpen", dict(textDocument=dict(
        uri=t, languageId="ent", version=1, text=tags)))
    ask(13, "hover", t, 1, 5)
    ask(14, "implementation", t, 1, 5)
    send("textDocument/didChange", dict(textDocument=dict(uri=g, version=2),
         contentChanges=[dict(text=game.replace("p.x + other.x", "p.y + other.x"))]))
    ask(15, "references", m, 1, 21, context=dict(includeDeclaration=False))
    ask(16, "rename", m, 1, 11, newName="Other")
    ask(17, "hover", g, 5, 7)
    # Importing a new export must not make an untouched caller ambiguous.
    left = root / "left.ent"
    left.write_text("fn oldName() -> i32 { 1 }\n")
    (root / "right.ent").write_text("fn newName() -> i32 { 2 }\n")
    (root / "caller.ent").write_text(
        "import left\nimport right\nfn run() -> i32 { newName() }\n")
    send("textDocument/didOpen", dict(textDocument=dict(
        uri=left.as_uri(), languageId="ent", version=1, text=left.read_text())))
    ask(18, "rename", left.as_uri(), 0, 4, newName="newName")
    send("shutdown", {}, id=100)
    send("exit", {})
    data = "\n// -----\n".join(messages) + "\n"
    raw = subprocess.check_output([sys.argv[1], "-lit-test"], input=data.encode())

results, errors = {}, {}
while raw.strip():
    header, raw = raw.lstrip().split(b"\r\n\r\n", 1)
    size = int(header.split(b":")[1])
    message = json.loads(raw[:size])
    raw = raw[size:]
    if "error" in message:
        errors[message["id"]] = message["error"]
    elif "id" in message:
        results[message["id"]] = message["result"]


def points(locations):
    return sorted((loc["range"]["start"]["line"], loc["range"]["start"]["character"])
                  for loc in locations)


assert set(errors) == {5, 16, 18}, errors
assert "caller.ent" in errors[18]["message"], errors[18]
assert len(results[1]) == 2, results[1]
assert len(results[2]) == 4, results[2]
changes = results[3]["changes"]
assert set(changes) == {m, g, e}, changes
assert points(changes[m]) == [(1, 21)]
assert points(changes[g]) == [(1, 29), (3, 33), (6, 44)], changes
assert points(results[4]["changes"][g]) == [(1, 18), (3, 20), (6, 9), (9, 17)], results[4]
summary = results[6]["contents"]["value"]
for fragment in ["Written by", "game::move", "Read by", "game::report",
                 "extra::inspect", "Prefabs", "game::origin"]:
    assert fragment in summary, summary
assert len(results[7]) == 4, results[7]
assert points(results[8]) == [(3, 31)], results[8]
assert "Scheduled by" in results[9]["contents"]["value"]
assert "Waited on by" in results[9]["contents"]["value"], results[9]
assert points(results[10]) == [(5, 7), (8, 9)], results[10]
assert len(results[11]) == 6, results[11]
assert len(results[12]["changes"][g]) == 2

roles = results[13]["contents"]["value"]
for fragment in ["Added by", "Removed by", "Without", "Queries", "mark", "clear"]:
    assert fragment in roles, roles
assert points(results[14]) == [(2, 7), (3, 7)]
assert len(results[15]) == 3, results[15]
assert "Waits for" not in results[17]["contents"]["value"], results[17]
