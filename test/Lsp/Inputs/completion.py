"""Ask at |, including where the editor buffer does not yet parse."""
import json
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

prelude = """import clock
component Position { x: f32, y: f64 }
component Velocity { dx: f32, dy: f32 }
enum Mode { Idle, Ready }
system move(dt: f32, count: i32) {
  let speed = dt * 2.0
  for p: mut Position, v: Velocity {
"""
messages = []


def send(method, params, **extra):
    messages.append(json.dumps(dict(jsonrpc="2.0", method=method, params=params, **extra)))


def ask(text, method="completion", **params):
    before, after = text.split("|")
    number = len(messages)
    uri = f"test:///completion{number}.ent"
    send("textDocument/didOpen", {"textDocument": dict(uri=uri, languageId="ent",
                                                       version=1, text=before + after)})
    position = dict(line=before.count("\n"),
                    character=len(before.split("\n")[-1].encode("utf-16-le")) // 2)
    send("textDocument/" + method, dict(textDocument=dict(uri=uri), position=position, **params),
         id=number)
    return number


send("initialize", {"capabilities": {}}, id=0)
fields = ask(prelude + "if true { p.|")
interpolation = ask(prelude + 'let label = "🌿 {p.x} {v.d|')
literal = ask(prelude + 'let label = "p.|')
escaped = ask(prelude + r'let label = "\{p.|')
after_error = ask(prelude + 'let broken = missing()\nlet value = Position(ball).|')
partial_query = ask(prelude + '} for q: Position without Vel|')
partial_keyword = ask("pre|")
# The type of a field that says what it starts as, without the value.
knob = ask("enum Mode { Idle, Ready }\n"
           "unique Knob { level: f32 = 1.0 + 2.0, kind: Mode = Mode.Ready, on: bool }\n"
           "system turn() { Knob.|")
partial = ask(prelude + 'let label = "🌿" v.d|')
shadow = ask(prelude + "for p: Velocity { p.|")
restored = ask(prelude + "for p: Velocity { let hidden = 1 } p.|")
locals_ = ask(prelude + "if true { let hidden = 1 } |")
closed = ask(prelude + "} p.|")
resource = ask(prelude + "Time.|")
qualified = ask(prelude + "clock::Time.f|")
cases = ask(prelude + "Mode.|")
query = ask(prelude + "} for q: mut |")
spawn = ask(prelude + "spawn { |")
remaining = ask(prelude + "spawn { Position { x: 1.0, y: 1.0 }, |")
tuple_names = ask(prelude + "let (width, height) = size()\n |")
init = ask(prelude + "spawn { Position { x: max(1.0, 2.0), |")
schedule = ask(prelude + "} } schedule frame() { |")
signature = ask(prelude + "} } schedule frame() { move(max(0.1, 0.2), |", "signatureHelp")
imports = ask("import clo|")
window = ask("import window\nworld { Window.w|")
valid = ask(prelude + "p.x| += dt } }")
typed = """table road { x: f32, y: i32 } = [ { x: 0.0, y: 1 } ]
fn first() -> row of road { road[0] }
fn pair() -> (f32, i64) { (1.0, 2) }
system test() {
  let a = first()
  let b = road[0]
  let (l, r) = pair()
  let n = if r > 0 { l * 2.0 } else { a.x }
  var nn: i64 = 4
  let flag = n > 1.0
  let number = n as i32
"""
values = ask(typed + "  |")
rows = [ask(typed + "  let value = " + receiver + ".|")
        for receiver in ("a", "b", "first()", "road[0]")]
iterated = ask(typed + "  for point in road { let z = point.|")
row_param = ask("fn get(point: row { x: i32 }) -> i32 { point.| }")
op_hover = ask(typed.replace("l *", "l |*") + "}", "hover")
field_hover = ask(typed.replace("a.x", "a.|x") + "}", "hover")
local_text = """import console
component P { x: f32 }
fn twice(x: f32) -> f32 { x + x }
system move(dt: f32) {
  let a = twice(dt)
  for p: mut P {
    let x = a + dt
    if true { let x = x * 2.0 p.x += x }
    p.x += x // x
    put("🌿 {x} x {p.x}")
  }
}
"""
def local(marker, method="definition", **params):
    return ask(local_text.replace(marker.replace("|", ""), marker, 1), method, **params)


decl = local("🌿 {|x}")
shadowed = local("p.x += |x }")
param = local("twice(|dt)")
binding = local("{|p.x}")
local_hover = local("let |x = a", "hover")
prepare = local("🌿 {|x}", "prepareRename")
rename = local("🌿 {|x}", "rename", newName="amount")
rename_param = local("twice(|dt)", "rename", newName="elapsed")
rename_query = local("for |p:", "rename", newName="point")
rename_shadow = local("p.x += |x }", "rename", newName="inner")
reject = [local("let |x = a", "rename", newName=name)
          for name in ("dt", "if", "a", "3bad", "x.y")]
prepare_field = local("p.|x +=", "prepareRename")
no_comment = local("// |x", "prepareRename")
no_literal = local("{x} |x", "prepareRename")
field = local("p.|x +=")
interpolated_field = local("{p.|x}")
multiline = """component Position { x: f32 }
component Velocity {
  x: f32,
  speed: i32
}
system update() {
  for p: Position, v: mut Velocity {
    v.sp|eed += 1
  }
}
"""
write_field = ask(multiline, "definition")
same_name = ask(multiline.replace("v.sp|eed += 1", "let x = v.|x"), "definition")
bad_field = ask(multiline.replace("sp|eed", "s|omething"), "definition")
entity_field = ask("component P { x: f32 }\nsystem read(e: entity) { if let n = P(e).|x { } }", "definition")
broken_field = ask(prelude + "p.|y +", "definition")
initial_field = ask(multiline.replace("sp|eed", "speed") +
                    "world { spawn { Velocity { x: 0.0, s|peed: 1 } } }", "definition")
external_field = ask("import console\nsystem log() { for entry: console::Print { let s = entry.li|ne } }", "definition")
resource_field = ask("import clock\nsystem log() { let n = Time.fra|me }", "definition")
module_hover = ask("import clo|ck", "hover")
qualified_hover = ask("import clock\nsystem run() { let n = clo|ck::Time.frame }", "hover")
resource_hover = ask("import clock\nsystem run() { let n = Time.fr|ame }", "hover")
api_call = ask("import window\nsystem draw() { window::cir|")
api_hover = ask("import window\nsystem draw() { window::cir|cle(1.0, 2.0, 3.0, 4) }", "hover")
api_signature = ask("import window\nsystem draw() { circle(1.0, |", "signatureHelp")
api_other = ask("import console\nsystem greet() { console::put_e|")
api_spawn = ask("import console\nsystem greet() { spawn { Pri|")
api_multiline = ask("import layout_window\nsystem show() { layout_window::says_padd|")
commented = """// A position in space.
component Position {
  // Distance from the left.
  x: f32,
  y: f32
}
// Move one step.
system step() { for p: Position { let n = p."""
member_doc = ask(commented + "x| } }")
member_hover = ask(commented + "|x } }", "hover")
local_doc = ask(commented + "x } } schedule frame() { ste|")
send("shutdown", {}, id=len(messages))
send("exit", {})
data = "\n// -----\n".join(messages) + "\n"
raw = subprocess.check_output([sys.argv[1], "-lit-test"], input=data.encode())
results = {}
errors = {}
while raw.strip():
    header, raw = raw.lstrip().split(b"\r\n\r\n", 1)
    size = int(header.split(b":")[1])
    message = json.loads(raw[:size])
    raw = raw[size:]
    if "error" in message:
        errors[message["id"]] = message["error"]
    elif "id" in message:
        results[message["id"]] = message["result"]


def items(number):
    return {entry["label"]: entry["detail"] for entry in results[number]}


assert items(interpolation) == {"dx": "f32", "dy": "f32"}, items(interpolation)
assert not items(literal) and not items(escaped)
assert items(after_error) == {"x": "f32", "y": "f64"}, items(after_error)
assert set(items(partial_query)) == {"Velocity"}
assert "prefab" in items(partial_keyword)
assert items(knob) == {"level": "f32", "kind": "Mode", "on": "bool"}, items(knob)
assert items(fields) == items(restored) == {"x": "f32", "y": "f64"}, items(fields)
assert items(partial) == items(shadow) == {"dx": "f32", "dy": "f32"}
assert items(locals_)["dt"] == "f32" and items(locals_)["p"] == "Position"
assert "speed" in items(locals_) and "hidden" not in items(locals_)
assert not items(closed)
assert items(resource) == {"now": "f64", "dt": "f32", "frame": "i64"}, items(resource)
assert items(qualified) == {"frame": "i64"}
assert set(items(cases)) == {"Idle", "Ready"}
assert set(items(query)) == set(items(spawn)) == {"Position", "Velocity"}, items(query)
assert set(items(remaining)) == {"Velocity"}
assert "width" in items(tuple_names) and "height" in items(tuple_names)
assert items(init) == {"y": "f64"}, items(init)
assert "move" in items(schedule) and "Position" not in items(schedule)
assert results[signature]["activeParameter"] == 1
assert results[signature]["signatures"][0]["parameters"][1]["label"] == "count: i32"
assert "clock" in items(imports)
assert items(window)["width"] == "i32"
assert items(valid) == {"x": "f32"}, items(valid)

for name, expected in dict(a="row", b="row", l="f32", r="i64", n="f32",
                           nn="i64", flag="bool", number="i32").items():
    assert items(values)[name] == expected, items(values)
for number in rows + [iterated]:
    assert items(number) == {"x": "f32", "y": "i32"}, items(number)
assert items(row_param) == {"x": "i32"}, items(row_param)
for number in (op_hover, field_hover, local_hover):
    assert "f32" in results[number]["contents"]["value"], results[number]


def start(value):
    return value["start"]["line"], value["start"]["character"]


for number, expected in [(decl, (6, 8)), (shadowed, (7, 18)), (param, (3, 12)), (binding, (5, 6))]:
    assert start(results[number][0]["range"]) == expected, results[number]
assert start(results[prepare]) == (9, 13)
assert start(results[prepare_field]) == (7, 32)
assert results[no_comment] is results[no_literal] is None
assert sorted(errors) == reject, errors


def edits(number):
    changes = results[number]["changes"][f"test:///completion{number}.ent"]
    return [start(change["range"]) for change in changes]


assert edits(rename) == [(6, 8), (7, 22), (8, 11), (9, 13)], edits(rename)
assert edits(rename_param) == [(3, 12), (4, 16), (6, 16)], edits(rename_param)
assert edits(rename_query) == [(5, 6), (7, 30), (8, 4), (9, 19)], edits(rename_query)
assert edits(rename_shadow) == [(7, 18), (7, 37)], edits(rename_shadow)

for number, point, size in [(field, (1, 14), 1), (interpolated_field, (1, 14), 1),
                            (write_field, (3, 2), 5), (same_name, (2, 2), 1),
                            (entity_field, (0, 14), 1), (broken_field, (1, 29), 1), (initial_field, (3, 2), 5)]:
    result, = results[number]
    assert start(result["range"]) == point, (number, result)
    assert result["range"]["end"]["character"] == point[1] + size
assert results[bad_field] == []
for number, module, name in [(external_field, "console", "line"), (resource_field, "clock", "frame")]:
    result, = results[number]
    assert result["uri"].endswith("/devices/" + module + ".ent"), result
    line, column = start(result["range"])
    source = Path(unquote(urlparse(result["uri"]).path)).read_text().splitlines()
    assert source[line][column:].startswith(name + ":"), result


def documentation(number, label):
    item, = [entry for entry in results[number] if entry["label"] == label]
    assert item["documentation"]["kind"] == "markdown"
    return item["documentation"]["value"]


clock_docs = documentation(imports, "clock")
assert "The clock:" in clock_docs and "```ent\nimport clock\nworld {" in clock_docs
for number in (module_hover, qualified_hover):
    assert results[number]["contents"]["value"] == clock_docs, results[number]
field_docs = documentation(resource, "frame")
assert "Time.frame: i64" in field_docs and "Seconds since the first tick" in field_docs
assert results[resource_hover]["contents"]["value"] == field_docs
assert "Window.width: i32" in documentation(window, "width")
circle = documentation(api_call, "circle")
assert "extern proc circle(x: f32" in circle and "A filled circle" in circle
assert "system draw()" in circle and "import window" in circle
assert results[api_hover]["contents"]["value"] == circle
call = results[api_signature]
assert call["activeParameter"] == 1
assert "A filled circle" in call["signatures"][0]["documentation"]["value"]
assert "system greet()" not in documentation(api_other, "put_error")
assert "system greet()" in documentation(api_spawn, "Print")
assert "-> text[126]" in documentation(api_multiline, "says_padding")
assert "Move one step." in documentation(local_doc, "step")
assert "Distance from the left." in documentation(member_doc, "x")
assert results[member_hover]["contents"]["value"].startswith(documentation(member_doc, "x"))
