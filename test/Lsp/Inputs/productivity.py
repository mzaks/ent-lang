"""Decode the editor protocol, including UTF-16 token deltas and import edits."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

source = """import zebra
import alpha
import alpha
import spare
// Keep this comment.
import clock // timing
component Point { x: f32 }
enum Mode { Idle, Ready }
system move(dt: f32) {
  for p: mut Point {
    let n = zebra::twice(dt)
    var count: i32 = 0
    let label = "🌿 {n} {p.x}"
    p.x += delta(n)
  }
}
schedule tick() { move(0.5) }
system texts() {
  let shown = "{1} hp"
  let cut = "{1} hp" as text[8]
}
"""
messages = []


def send(method, params, **kwargs):
    messages.append(json.dumps(dict(jsonrpc="2.0", method=method, params=params, **kwargs)))


def span(start, end):
    return dict(start=dict(line=start, character=0), end=dict(line=end, character=0))


with tempfile.TemporaryDirectory() as folder:
    root = Path(folder).resolve()
    for module, name in [('alpha', 'delta'), ('zebra', 'twice'), ('spare', 'extra')]:
        (root / (module + '.ent')).write_text(f'fn {name}(x: f32) -> f32 {{ x + x }}\n')
    doc = dict(uri=(root / 'demo.ent').as_uri())
    send('initialize', dict(capabilities={}, rootUri=root.as_uri()), id=0)
    send('textDocument/didOpen', dict(textDocument=dict(
        **doc, version=1, languageId='ent', text=source)))
    for i, limits in [(1, span(0, 17)), (2, span(10, 11)), (3, span(11, 12))]:
        send('textDocument/inlayHint', dict(textDocument=doc, range=limits), id=i)
    send('textDocument/semanticTokens/full', dict(textDocument=doc), id=4)
    for i, only in [(5, 'source.organizeImports'), (6, 'quickfix')]:
        send('textDocument/codeAction', dict(textDocument=doc, range=span(0, 17),
             context=dict(diagnostics=[], only=[only])), id=i)
    send('textDocument/inlayHint', dict(textDocument=doc, range=span(17, 22)), id=8)
    send('shutdown', {}, id=7)
    send('exit', {})
    raw = subprocess.check_output([sys.argv[1], '-lit-test'],
                                  input=('\n// -----\n'.join(messages) + '\n').encode())

results = {}
while raw.strip():
    header, raw = raw.lstrip().split(b'\r\n\r\n', 1)
    size = int(header.split(b':')[1])
    message = json.loads(raw[:size])
    raw = raw[size:]
    assert 'error' not in message, message
    if 'id' in message:
        results[message['id']] = message['result']
    else:
        assert not [d for d in message['params']['diagnostics'] if d['severity'] == 1], message

caps = results[0]['capabilities']
assert caps['inlayHintProvider']
assert results[2] == [dict(position=dict(line=10, character=9), label=': f32', kind=1)], results
assert not results[3] and len(results[1]) == 2, results[1]
# The size of a text is shown only where the program chose it.
assert [hint['label'] for hint in results[8]] == [': text', ': text[8]'], results[8]
legend = caps['semanticTokensProvider']['legend']['tokenTypes']
data = results[4]['data']
line = col = 0
tokens = []
for i in range(0, len(data), 5):
    rows, offset, length, kind, flags = data[i:i+5]
    line += rows
    col = offset if rows else col + offset
    encoded = source.splitlines()[line].encode('utf-16-le')
    word = encoded[2*col:2*(col+length)].decode('utf-16-le')
    tokens.append((line, word, legend[kind], flags))
for token in [(6, 'Point', 'struct', 1), (6, 'x', 'property', 1),
              (7, 'Idle', 'enumMember', 1), (8, 'move', 'method', 1),
              (8, 'dt', 'parameter', 1), (10, 'zebra', 'namespace', 0),
              (10, 'twice', 'function', 0), (12, 'n', 'variable', 2),
              (12, 'x', 'property', 0), (16, 'tick', 'event', 1)]:
    assert token in tokens, (token, tokens)
action, = results[5]
assert action['kind'] == 'source.organizeImports'
assert action['edit']['changes'][doc['uri']] == [
    dict(range=span(0, 4), newText='import alpha\nimport zebra\n')], action
assert results[6] == []
