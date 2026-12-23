"""Typing in a large program: the server reads on while the compiler is at
the text, completes by what was known before, and answers the rest by the
newest text. By the order of what it says, not by a clock."""
import json
import subprocess
import sys

uri = "file:///nowhere/large.ent"
head = """component Position { x: f32, y: f64 } capacity 8
table road { near: f32, lanes: i32 } = [ { near: 0.0, lanes: 1 } ]
fn first() -> row of road { road[0] }
"""
# (Large enough to take the compiler far longer than completion waits.)
body = "".join("system s%d() { for p: mut Position { %s } }\n" %
               (k, " ".join(f"p.x = p.x * {n}.0 + {k}.0" for n in range(60)))
               for k in range(500))
last = "system last() {\n  let found = first()\n  for p: mut Position { p.x += found.near }\n}\n"
text = head + body + last
line = text[:text.index("p.x += found")].count("\n")

server = subprocess.Popen([sys.argv[1]], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
key = 0


def send(**message):
    data = json.dumps(dict(jsonrpc="2.0", **message)).encode()
    server.stdin.write(b"Content-Length: %d\r\n\r\n" % len(data) + data)
    server.stdin.flush()


def ask(method, at=None, **params):
    global key
    key += 1
    if at:
        params["position"] = dict(line=at[0], character=at[1])
    send(id=key, method=method, params=dict(textDocument=dict(uri=uri), **params))
    return key


def read():
    size = 0
    while row := server.stdout.readline().strip():
        if row.lower().startswith(b"content-length"):
            size = int(row.split(b":")[1])
    assert size, "the server stopped"
    return json.loads(server.stdout.read(size))


def until(done):
    """What it says up to the message `done` is true of."""
    said = []
    while not said or not done(said[-1]):
        said.append(read())
    return said


def answer(number):
    return lambda message: message.get("id") == number


def version(number):
    return lambda message: message.get("params", {}).get("version") == number


def change(number, new):
    send(method="textDocument/didChange", params=dict(
        textDocument=dict(uri=uri, version=number), contentChanges=[dict(text=new)]))


def labels(message):
    return {item["label"] for item in message["result"]}


until(answer(ask("initialize", capabilities={})))
send(method="textDocument/didOpen", params=dict(textDocument=dict(
    uri=uri, languageId="ent", version=1, text=text)))
assert until(version(1))[-1]["params"]["diagnostics"] == []

# A line above and a dot: what `found` is comes from before the edit, and
# is there before the compiler is through with the new text.
new = "// above\n" + text.replace("found.near", "found.")
column = new.splitlines()[line + 1].index("found.") + len("found.")
change(2, "// above\n" + text)
change(3, new)
said = until(answer(ask("textDocument/completion", (line + 1, column))))
assert len(said) == 1, "completion waited for the compiler"
assert {"near", "lanes"} <= labels(said[0]), said[0]

# Keys in a row, and questions between them. The compiler's findings are of
# the last text only, or of one it was through with before.
hover = ask("textDocument/hover", (line + 1, 7))
outline = ask("textDocument/documentSymbol")
for number in range(4, 9):
    change(number, "// above\n" * number + text)
final = "// above\n" * 9 + text.replace("p.x += found.near", "p.x += found.neer")
change(9, final)
fresh = ask("textDocument/hover", (line + 9, final.splitlines()[line + 9].index("found")))
other = ask("workspace/symbol", query="no such thing")
said = until(version(9)) + until(answer(fresh))
order = [message.get("id") for message in said]
versions = [m["params"]["version"] for m in said if "params" in m]
assert versions == sorted(versions) and len(versions) <= 3, versions
(old,) = [m for m in said if m.get("id") == hover]
assert old["error"]["code"] == -32801, old  # (ContentModified)
(whole,) = [m for m in said if m.get("id") == outline]
assert [s["name"] for s in whole["result"]][-1] == "last"
assert whole["result"][-1]["range"]["start"]["line"] == line + 9 - 2, whole["result"][-1]
assert order.index(other) < order.index(fresh), "the hover kept the others waiting"
assert "near: f32" in said[-1]["result"]["contents"]["value"], said[-1]
(found,) = [m for m in said if version(9)(m)]
(finding,) = found["params"]["diagnostics"]
assert finding["range"]["start"]["line"] == line + 9, finding
assert "no field 'neer'" in finding["message"], finding

# Closed while the compiler is at it, and left the same way.
change(10, text)
gone = ask("textDocument/hover", (line, 7))
send(method="textDocument/didClose", params=dict(textDocument=dict(uri=uri)))
assert "error" in until(answer(gone))[-1]
send(method="textDocument/didOpen", params=dict(textDocument=dict(
    uri=uri, languageId="ent", version=1, text=text)))
until(answer(ask("shutdown")))
send(method="exit", params={})
server.stdin.close()
assert server.wait(60) == 0
