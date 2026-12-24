"""Apply the actual LSP edits and recheck the result in a fresh document."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def ask(path, text, offset):
    uri = path.as_uri()
    messages = []

    def send(method, params, **extra):
        messages.append(json.dumps(dict(jsonrpc="2.0", method=method, params=params, **extra)))

    send("initialize", {"capabilities": {}}, id=0)
    send("textDocument/didOpen", {"textDocument": {
        "uri": uri, "languageId": "ent", "version": 1, "text": text}})
    for i, (pos, kind) in enumerate([(offset, "quickfix"), (0, "quickfix"),
                                     (offset, "refactor")], 1):
        p = {"line": text.count("\n", 0, pos),
             "character": pos - text.rfind("\n", 0, pos) - 1}
        send("textDocument/codeAction", {
            "textDocument": {"uri": uri}, "range": {"start": p, "end": p},
            "context": {"diagnostics": [], "only": [kind]}}, id=i)
    send("shutdown", {}, id=4)
    send("exit", {})
    data = "\n// -----\n".join(messages) + "\n"
    raw = subprocess.check_output([sys.argv[1], "-lit-test"], input=data.encode())
    results = {}
    while raw.strip():
        header, raw = raw.lstrip().split(b"\r\n\r\n", 1)
        size = int(header.split(b":")[1])
        message = json.loads(raw[:size])
        raw = raw[size:]
        if "id" in message:
            results[message["id"]] = message["result"]
        else:
            diagnostics = message["params"]["diagnostics"]
    assert results[0]["capabilities"]["codeActionProvider"]
    assert results[2] == results[3] == [], results
    return [d for d in diagnostics if d["severity"] == 1], results[1]


def verify(path, marked, replacement):
    before, after = marked.split("|")
    text = before + after
    errors, actions = ask(path, text, len(before))
    assert errors, text
    if replacement is None:
        assert not actions, actions
        return
    action, = actions
    assert action["kind"] == "quickfix" and action["title"] in errors[0]["message"]
    edit, = action["edit"]["changes"][path.as_uri()]
    assert edit["newText"] == replacement, edit

    def offset(pos):
        return sum(map(len, text.splitlines(True)[:pos["line"]])) + pos["character"]

    start, end = (offset(edit["range"][key]) for key in ("start", "end"))
    fixed = text[:start] + replacement + text[end:]
    assert ask(path, fixed, 0) == ([], []), fixed


with tempfile.TemporaryDirectory() as root:
    path = Path(root) / "main.ent"
    decl = "component Position { speed: i32 }\n"
    verify(path, "system step() { let n = Ti|me.frame }", "import clock\n")
    verify(path, decl + "system move() { for p: Position { |p.speed = 1 } }", "mut ")
    verify(path, decl + "system move() { for p: Pos|iton { let n = p.speed } }", "Position")
    verify(path, decl + "system move() { for p: Position { let n = p.sp|ed } }", "speed")
    verify(path, decl + "system move() { for p: mut Position { p.sp|ed = 1 } }", "speed")
    verify(path, 'world { spawn { Pr|int { line: "hi" } } }', "import console\n")
    verify(path, 'fn size(x: f32) -> f32 { a|bs(x) }', "import math\n")
    verify(path, "component Pair { x: i32, y: i32 }\n"
           "system read() { for p: Pair { let n = p.|z } }", None)
    verify(path, "component Pair { x: i32, y: i32 }\n"
           "world { spawn { |Pair { x: 1 } } }", None)
    (path.parent / "broken.ent").write_text(decl + "system bad() { for p: Positon {} }")
    verify(path, "import |broken\n", None)

    # Request a fix for a later error while earlier ones are still present.
    source = Path(__file__).with_name("multiple.ent").read_text()
    errors, actions = ask(path, source, source.index("wdth"))
    assert [d["range"]["start"]["line"] for d in errors] == [3, 4, 6, 9, 10, 11, 12], errors
    action, = actions
    edit, = action["edit"]["changes"][path.as_uri()]
    assert edit["newText"] == "width" and edit["range"] == errors[2]["range"]
    corrected = source.replace("wdth", edit["newText"])
    remaining, actions = ask(path, corrected, corrected.index("p.width") + 2)
    assert remaining == errors[:2] + errors[3:] and not actions, remaining

    source = decl + "system step() { for p: Position { p.sped = 1 p.speeed = 2 } }"
    errors, actions = ask(path, source, source.index("speeed"))
    assert len(errors) == 2 and len(actions) == 1, errors
    source = "system bad() {\n" + "".join(f"let n{i} = missing{i}\n" for i in range(20)) + "}"
    errors, _ = ask(path, source, 0)
    assert len(errors) == 8, errors

    # Keep healthy fields, and avoid reporting that a field vanished when
    # its declaration was skipped due to an invalid type.
    source = """component Bad { w: Foo, k: i32, h: Bar } capacity 8
unique Test: Invalid
system check() { for t: Bad { t.w = 1 } }
system b() { let x = absent }
"""
    errors, _ = ask(path, source, 0)
    assert [d["message"].split("'")[1] for d in errors] == ["Foo", "Bar", "Invalid", "absent"], errors
