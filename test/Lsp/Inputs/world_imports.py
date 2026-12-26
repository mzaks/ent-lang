"""Organize Imports must preserve both direct and indirect world setup."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def organize(path, source):
    doc = dict(uri=path.as_uri())
    pos = dict(line=0, character=0)
    messages = [
        ('initialize', dict(rootUri=path.parent.as_uri(), capabilities={})),
        ('textDocument/didOpen', dict(textDocument=dict(
            **doc, version=1, languageId='ent', text=source))),
        ('textDocument/codeAction', dict(textDocument=doc, range=dict(start=pos, end=pos),
             context=dict(only=['source.organizeImports'], diagnostics=[]))),
        ('shutdown', {}),
        ('exit', {}),
    ]
    requests = [json.dumps(dict(jsonrpc='2.0', method=method, params=params,
                                **({'id': i} if i in (0, 2, 3) else {})))
                for i, (method, params) in enumerate(messages)]
    raw = subprocess.check_output([sys.argv[1], '-lit-test'],
                                  input=('\n// -----\n'.join(requests) + '\n').encode())
    while raw.strip():
        header, raw = raw.lstrip().split(b'\r\n\r\n', 1)
        size = int(header.split(b':')[1])
        message = json.loads(raw[:size])
        raw = raw[size:]
        if message.get('id') != 2:
            continue
        action, = message['result']
        assert action['kind'] == 'source.organizeImports'
        lines = source.splitlines(keepends=True)
        for edit in reversed(action['edit']['changes'][doc['uri']]):
            start, end = edit['range']['start'], edit['range']['end']
            assert start['character'] == end['character'] == 0
            lines[start['line']:end['line']] = [edit['newText']]
        return ''.join(lines)
    raise AssertionError('No code action response')


with tempfile.TemporaryDirectory() as folder:
    root = Path(folder).resolve()
    modules = {
        'shared': 'unique Value: i32\nworld { Value = 1 }',
        'second': 'import shared\nworld { Value = Value * 10 + 2 }',
        'wrapper': 'import second\nfn identity(n: i32) -> i32 { n }',
        'alpha': 'import shared\nworld { Value = Value * 10 + 3 }',
        'zfn': 'fn twice(n: i32) -> i32 { n + n }',
        'afn': 'fn plus(n: i32) -> i32 { n + 1 }',
    }
    for module, text in modules.items():
        (root / (module + '.ent')).write_text(text + '\n')
    path = root / 'main.ent'
    source = """import wrapper
import zfn
import afn
import alpha
import shared
import console
system show() {
  let n = plus(twice(Value))
  spawn { Print { line: "{Value} {n}" } }
}
schedule frame() { show() write() }
main { frame() }
"""

    def run(text):
        path.write_text(text)
        return subprocess.check_output([*sys.argv[2:], str(path)], text=True).strip()

    assert run(source) == '123 247'
    edited = organize(path, source)
    assert edited == source.replace('import zfn\nimport afn', 'import afn\nimport zfn'), edited
    assert run(edited) == '123 247'
    # Control: crossing the two initialization boundaries is observable.
    swapped = 'import alpha\nimport wrapper\nimport afn\nimport zfn\n' + edited.split('\n', 4)[4]
    assert run(swapped) == '132 265'
