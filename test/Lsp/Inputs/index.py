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
base = "component Shared { x: f32 } capacity 8\n"
# (Another module between: what it changes reaches those that import it.)
middle = "import base\nsystem between() { for s: mut Shared { s.x += 1.0 } }\n"


def user(k):
    text = "import %s\n" % ("middle\nimport base" if k == 0 else "base")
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
    assert len(found) == 1 + 25 * (FILES - 1), len(found)
    # (Not of one that does not have the word.)
    assert client.read() == [name for name in everything if name not in ("user2", "middle")]

    # Leaving in the middle of it.
    client.change(module, "// moved down again\n" + base)
    client.at("hover", module, 1, 12)
    client.ask("shutdown", {})
    client.send(method="exit", params={})
    client.server.stdin.close()
    assert client.server.wait(30) == 0
