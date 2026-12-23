"""A module that many files import: hovering over it answers before all of
them are read, and an edit has only the edited file and its importers read
again. By what the server's log says it reads, not by a clock."""
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

FILES = 150
base = "component Shared { x: f32, k: i32 } capacity 8\n"
# (Another module between: what it changes reaches those that import it.)
middle = "import base\nsystem between() { for s: mut Shared { s.x += 1.0 } }\n"


def user(k):
    text = "import %s\n" % ("middle\nimport base" if k == 0 else "base")
    if k == 1:
        text += "system turns() { for s: mut Shared in turn by s.k { s.x += 1.0 } }\n"
    return text + "".join(
        f"system s{k}_{n}() {{ for s: mut Shared {{ s.x += {n}.0 }} }}\n" for n in range(25))


class Client:
    def __init__(self, server, root):
        self.log = open(root / "log", "w")
        self.said = open(root / "log")  # (its own place in the file)
        self.server = subprocess.Popen([server, "-log=verbose"], stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=self.log)
        self.key = 0
        self.ask("initialize", dict(rootUri=root.as_uri(), capabilities={}))

    def send(self, **message):
        data = json.dumps(dict(jsonrpc="2.0", **message)).encode()
        self.server.stdin.write(b"Content-Length: %d\r\n\r\n" % len(data) + data)
        self.server.stdin.flush()

    def ask(self, method, params):
        self.key += 1
        self.send(id=self.key, method=method, params=params)
        while True:
            size = 0
            while line := self.server.stdout.readline().strip():
                if line.lower().startswith(b"content-length"):
                    size = int(line.split(b":")[1])
            assert size, "the server stopped"
            message = json.loads(self.server.stdout.read(size))
            if message.get("id") == self.key:
                assert "error" not in message, message
                return message["result"]

    def read(self):
        """The files it has read since the last time this was asked."""
        lines = self.said.readlines()
        return sorted(Path(line.split("index ")[1].strip()).stem
                      for line in lines if "index /" in line)

    def open(self, path):
        self.send(method="textDocument/didOpen", params=dict(textDocument=dict(
            uri=path.as_uri(), languageId="ent", version=1, text=path.read_text())))

    def change(self, path, text):
        self.send(method="textDocument/didChange", params=dict(
            textDocument=dict(uri=path.as_uri(), version=2), contentChanges=[dict(text=text)]))

    def at(self, method, path, line, column, **more):
        return self.ask("textDocument/" + method, dict(textDocument=dict(uri=path.as_uri()),
                        position=dict(line=line, character=column), **more))

    def hover(self, path):
        """What the hover over Shared says, and how many files are left."""
        text = self.at("hover", path, 0, 12)["contents"]["value"]
        left = re.search(r"Still reading (\d+) of (\d+)", text)
        return text, int(left[1]) if left else 0

    def whole(self, path):
        end = time.time() + 120
        while True:
            text, left = self.hover(path)
            if not left:
                return text
            assert time.time() < end, text
            time.sleep(0.05)


with tempfile.TemporaryDirectory() as folder:
    root = Path(folder).resolve()
    module, between = root / "base.ent", root / "middle.ent"
    module.write_text(base)
    between.write_text(middle)
    users = [root / f"user{k}.ent" for k in range(FILES)]
    for k, path in enumerate(users):
        path.write_text(user(k))
    # A copy of the project inside it, as an editor's extension may check one
    # out, is a project of its own: nothing of it is found or renamed.
    (root / ".git").mkdir()
    copy = root / "grammars" / "copy"
    (copy / ".git").mkdir(parents=True)
    for path in (module, users[3]):
        (copy / path.name).write_text(path.read_text())
    client = Client(sys.argv[1], root)
    for path in (module, users[0], users[1]):
        client.open(path)

    # The declaration is there at once, whatever is still to be read.
    first, _ = client.hover(module)
    assert "component Shared" in first, first
    text = client.whole(module)
    for k in range(FILES):
        assert f"`user{k}::s{k}_24`" in text, k
    assert "`middle::between`" in text
    everything = sorted(path.stem for path in [module, between, *users])
    assert client.read() == everything
    client.whole(module)
    assert client.read() == []

    # One file edited: that one is read again.
    client.change(users[1], user(1).replace("s1_24", "renamed"))
    text = client.whole(module)
    assert client.read() == ["user1"]
    assert "`user1::renamed`" in text and "s1_24" not in text

    # A module between edited on disk: itself and the one that imports it.
    # What was a write of Shared.x is none now.
    between.write_text("import base\n// nothing\n")
    assert "middle::between" not in client.whole(module)
    assert client.read() == ["middle", "user0"]

    # A file taken away is gone; the others stay read.
    users[2].unlink()
    assert "user2::" not in client.whole(module)
    assert client.read() == []

    # The module itself: all of its importers. References wait for them.
    client.change(module, "// moved down\n" + base)
    found = client.at("references", module, 1, 12, context=dict(includeDeclaration=True))
    assert len(found) == 1 + 1 + 25 * (FILES - 1), len(found)
    # (Not of one that does not have the word.)
    assert client.read() == [name for name in everything if name not in ("user2", "middle")]

    # While all are read again for the one, the other is answered: a file of
    # its own, by a request that is sent after it.
    def later(method, path, line, column, **more):
        client.key += 1
        client.send(id=client.key, method="textDocument/" + method, params=dict(
            textDocument=dict(uri=path.as_uri()), position=dict(line=line, character=column), **more))
        return client.key

    def replies(*keys):
        """The answers to these, in the order in which they come."""
        found = []
        while len(found) < len(keys):
            size = 0
            while line := client.server.stdout.readline().strip():
                if line.lower().startswith(b"content-length"):
                    size = int(line.split(b":")[1])
            assert size, "the server stopped"
            message = json.loads(client.server.stdout.read(size))
            if message.get("id") in keys:
                found.append(message)
        return found

    alone = root / "alone.ent"
    alone.write_text("component Alone { x: f32 } capacity 8\n")
    client.open(alone)
    client.at("documentSymbol", alone, 0, 0)

    def whileBusy(method, **more):
        """`method` on Shared after an edit of its module, and a completion."""
        whileBusy.edits += 1
        client.change(module, "// moved down\n" * whileBusy.edits + base)
        busy = later(method, module, whileBusy.edits, 12, **more)
        other = later("completion", alone, 0, 0)
        first, second = replies(busy, other)
        assert first["id"] == other, method + " kept the others waiting"
        assert "error" not in second, second
        return second["result"]
    whileBusy.edits = 1

    assert len(whileBusy("references", context=dict(includeDeclaration=True))) == len(found)
    assert len(whileBusy("implementation")) >= 25 * (FILES - 1)
    edits = whileBusy("rename", newName="Common")["changes"]
    assert sum(map(len, edits.values())) == len(found), {k: len(v) for k, v in edits.items()}
    # (The same as putting them in and reading the files again.)
    turned = [e for e in edits[users[1].as_uri()] if e["range"]["start"]["line"] == 1]
    assert len(turned) == 1, turned

    # Two at a time, and the document of a third changed meanwhile.
    client.change(module, "// again\n" + base)
    one = later("rename", module, 1, 12, newName="Common")
    two = later("rename", module, 1, 12, newName="Joint")
    for message in replies(one, two):
        name = "Common" if message["id"] == one else "Joint"
        changes = message["result"]["changes"]
        assert sum(map(len, changes.values())) == len(found)
        assert {e["newText"] for list in changes.values() for e in list} == {name}
    client.change(module, "// again\n// again\n" + base)
    gone = later("references", module, 2, 12, context=dict(includeDeclaration=True))
    kept = later("references", users[0], 3, 28, context=dict(includeDeclaration=True))
    client.change(module, "// again\n" + base)
    for message in replies(gone, kept):
        if message["id"] == gone:
            assert message["error"]["code"] == -32801, message  # (ContentModified)
        else:
            assert len(message["result"]) == len(found), len(message["result"])

    # A name that one of the files has: refused, by the first that has it.
    taken = root / "taken.ent"
    taken.write_text("import base\ncomponent Taken { y: f32 } capacity 8\n"
                     "system t() { for s: Shared, t: mut Taken { t.y = s.x } }\n")
    key = later("rename", module, 1, 12, newName="Taken")
    (message,) = replies(key)
    assert "already uses this name" in message["error"]["message"], message

    # Leaving in the middle of it.
    client.change(module, "// moved down again\n" + base)
    client.at("hover", module, 1, 12)
    client.ask("shutdown", {})
    client.send(method="exit", params={})
    client.server.stdin.close()
    assert client.server.wait(30) == 0
