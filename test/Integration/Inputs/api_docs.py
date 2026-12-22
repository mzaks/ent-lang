"""Check the generated reference against the bundled sources."""
from html.parser import HTMLParser
from pathlib import Path
import sys


class Reference(HTMLParser):
    def __init__(self):
        super().__init__()
        self.modules = set()
        self.symbols = {}
        self.ids = set()
        self.links = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            assert attrs["id"] not in self.ids, attrs["id"]
            self.ids.add(attrs["id"])
        if tag == "section":
            self.modules.add(attrs["id"])
        if tag == "article":
            self.current = attrs["id"]
        if tag == "a":
            href = attrs["href"]
            if href.startswith("#"):
                self.links.add(href[1:])
            if attrs.get("class") == "source":
                self.symbols[self.current] = href


root = Path(__file__).resolve().parents[3]
sources = {p.stem: p for folder in ("devices", "lib") for p in (root / folder).glob("*.ent")}
html = Path(sys.argv[1]).read_text(encoding="utf-8")
page = Reference()
page.feed(html)
assert page.modules == set(sources)
assert page.links <= page.ids, page.links - page.ids
assert set(page.symbols) == {key for key in page.ids if "::" in key}
assert {"layout::Inside", "console::Print", "window::Window", "math::exp_bits",
        "markdown::MD_HEADING", "layout_window::caption"} <= page.symbols.keys()
for module, path in sources.items():
    lines = path.read_text(encoding="utf-8").splitlines()
    entries = [(key, url) for key, url in page.symbols.items() if key.startswith(module + "::")]
    assert entries, module
    for key, url in entries:
        source, line = url.split("#L")
        assert source.endswith("/" + path.relative_to(root).as_posix()), source
        assert key.split("::")[1] in lines[int(line) - 1], key
assert "table exp_bits: u64</pre>" in html
assert "for p: Print { put(p.line) }" not in html
assert "system greet() { spawn" in html
