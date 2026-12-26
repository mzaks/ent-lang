"""Generate the terminal and offline references from the bundled ent-lang sources."""

import argparse
from dataclasses import dataclass
from html import escape
from pathlib import Path
import re
import textwrap

ROOT = Path(__file__).resolve().parents[1]
# The bundled modules put each top-level declaration in column one.
# Reject new declaration forms rather than silently dropping them.
DECL = re.compile(
    r"^(?:(extern|transient|gpu) )?"
    r"(fn|proc|system|schedule|prefab|component|enum|unique|relation|buffer|"
    r"tag|archetype|table|const|index|set|import)\s+"
    r"(?:\([^)]*\)\s*-\s*\[\s*)?(\w+)")
CALLABLES = {"fn", "proc", "system", "schedule", "prefab"}


@dataclass
class Entry:
    name: str
    kind: str
    signature: str
    comment: str
    line: int


@dataclass
class Module:
    name: str
    path: str
    intro: str
    imports: list
    entries: list


def comment(lines):
    return "\n".join(line[2:].removeprefix(" ").rstrip() for line in lines).strip()


def module(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    header = 0
    while header < len(lines) and lines[header].startswith("//"):
        header += 1
    result = Module(path.stem, path.relative_to(ROOT).as_posix(),
                    comment(lines[:header]), [], [])
    names = set()
    for i, line in enumerate(lines):
        if not re.match(r"^[A-Za-z_]", line) or line.startswith("world {"):
            continue
        match = DECL.match(line)
        if not match:
            raise ValueError(f"{path}:{i + 1}: unsupported declaration")
        _, kind, name = match.groups()
        if kind == "import":
            result.imports.append(name)
            continue
        if name in names:
            raise ValueError(f"{path}:{i + 1}: duplicate declaration {name}")
        names.add(name)
        start = i
        while start > header and lines[start - 1].startswith("//"):
            start -= 1
        # Include multiline parameters, fields, result types and capacities.
        # Bodies and literal table contents are implementation details.
        parts = []
        depth = 0
        for j in range(i, len(lines)):
            part = lines[j].split("//", 1)[0].rstrip()
            if kind in CALLABLES:
                part = part.partition("{")[0].rstrip()
            if kind == "table":
                part = part.partition("=")[0].rstrip()
            parts.append(part)
            depth += sum(part.count(c) for c in "({[") - sum(part.count(c) for c in ")}]")
            if depth <= 0 and not (j + 1 < len(lines) and
                                   lines[j + 1].lstrip().startswith("->")):
                break
        if depth:
            raise ValueError(f"{path}:{i + 1}: incomplete declaration")
        result.entries.append(Entry(name, kind, "\n".join(parts).rstrip(),
                                    comment(lines[start:i]), i + 1))
    return result


def modules():
    return [module(path) for directory in ("devices", "lib")
            for path in sorted((ROOT / directory).glob("*.ent"))]


def prose(text):
    blocks = []
    for block in text.split("\n\n"):
        if block.startswith("  "):
            blocks.append("<pre>" + escape(textwrap.dedent(block)) + "</pre>")
        elif block:
            body = re.sub(r"`([^`]+)`", r"<code>\1</code>", escape(block))
            blocks.append("<p>" + body + "</p>")
    return "".join(blocks)


def render(items):
    nav, sections = [], []
    previous = None
    for m in items:
        group = "Devices" if m.path.startswith("devices/") else "Libraries"
        if group != previous:
            nav.append(f"<h2>{group}</h2>")
        previous = group
        name = escape(m.name)
        nav.append(f'<a href="#{name}">{name}<small>{len(m.entries)}</small></a>')
        links = ", ".join(f'<a href="#{escape(imp)}">{escape(imp)}</a>' for imp in m.imports)
        dependencies = f'<p class="deps">Imports {links}</p>' if links else ""
        sections.append(f'''<section id="{name}">
<header><span>{group} / {escape(m.path)}</span>
<h1>{name}</h1><pre>import {name}</pre>
{prose(m.intro)}{dependencies}</header>''')
        for e in m.entries:
            key = name + "::" + escape(e.name)
            url = f"https://github.com/mzaks/ent-lang/blob/main/{m.path}#L{e.line}"
            sections.append(f'''<article id="{key}">
<div><a class="kind" href="#{key}">{e.kind}</a>
<h2><a href="#{key}">{escape(e.name)}</a></h2>
<a class="source" href="{escape(url)}">{escape(m.path)} · {e.line} ↗</a></div>
<pre>{escape(e.signature)}</pre>{prose(e.comment)}</article>''')
        sections.append("</section>")
    template = Path(__file__).with_name("ent_api.html.in").read_text(encoding="utf-8")
    logo = (ROOT / "docs/ent-lang.svg").read_text(encoding="utf-8")
    return (template.replace("<!--LOGO-->", logo).replace("<!--NAV-->", "\n".join(nav))
            .replace("<!--CONTENT-->", "\n".join(sections)))


def main(argv):
    parser = argparse.ArgumentParser(prog="ent doc", description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("topic", nargs="?", help="module or module::symbol")
    action.add_argument("--search", metavar="TERM", help="find names, signatures and comments")
    action.add_argument("--html", metavar="FILE", type=Path, help="write the offline reference")
    args = parser.parse_args(argv)
    try:
        items = modules()
        if args.html:
            args.html.write_text(render(items), encoding="utf-8")
            return 0
    except (OSError, ValueError) as error:
        parser.exit(1, f"ent doc: {error}\n")
    if args.search is not None:
        term = args.search.strip().casefold()
        if not term:
            parser.error("enter a search term")
        found = False
        for m in items:
            if term in (m.name + " " + m.intro).casefold():
                print(f"import {m.name}")
                found = True
            for e in m.entries:
                key = m.name + "::" + e.name
                if term in (key + " " + e.signature + " " + e.comment).casefold():
                    print(f"{key}    {' '.join(e.signature.split())}")
                    found = True
        if not found:
            parser.exit(1, f"No matches for {args.search!r}\n")
    elif args.topic:
        name, sep, symbol = args.topic.partition("::")
        for m in items:
            if name != m.name:
                continue
            if not sep:
                print(f"import {name}\n\n{m.intro}\n")
                if m.imports:
                    print("Imports " + ", ".join(m.imports) + "\n")
                for e in m.entries:
                    print(e.signature)
                return 0
            for e in m.entries:
                if e.name == symbol:
                    print(f"import {name}\n\n{e.signature}\n")
                    description = e.comment or next(
                        (part for part in m.intro.split("\n\n")
                         if f"`{symbol}`" in part and not part.startswith("  ")), "")
                    if description:
                        print(description + "\n")
                    print(f"{m.path}:{e.line}")
                    return 0
        parser.exit(1, f"Unknown topic {args.topic!r}. Try ent doc --search {symbol or name}\n")
    else:
        print("Use ent doc MODULE, ent doc MODULE::NAME or ent doc --search TERM")
        for label, folder in (("Devices", "devices/"), ("Libraries", "lib/")):
            print("\n" + label)
            for m in items:
                if m.path.startswith(folder):
                    summary = textwrap.shorten(m.intro.split("\n\n")[0], 69, placeholder="…")
                    print(f"  {m.name:17} {summary}")
    return 0
