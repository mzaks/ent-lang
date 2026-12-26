"""Debug Adapter Protocol for serial native ent-lang programs and test cases."""

import codecs
import json
import operator
import os
from pathlib import Path
from queue import Empty, Queue
import re
import signal
import struct
import subprocess
import sys
import threading


def requests(stream, queue):
    try:
        while True:
            headers = {}
            while True:
                line = stream.readline()
                if not line:
                    return
                if not line.strip():
                    break
                key, value = line.decode("ascii").split(":", 1)
                headers[key.lower()] = value.strip()
            length = int(headers["content-length"])
            if not 0 < length <= 16 * 1024 * 1024:
                return
            request = json.loads(stream.read(length))
            queue.put(("request", request))
            if request.get("command") in ("disconnect", "terminate"):
                return
    finally:
        queue.put(("closed", None))


def background(function, *args):
    thread = threading.Thread(target=function, args=args, daemon=True)
    thread.start()
    return thread


def output(stream, category, queue):
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    with stream:
        while True:
            data = stream.read1(8192)
            text = decoder.decode(data, final=not data)
            if text:
                queue.put(("output", dict(category=category, output=text)))
            if not data:
                return


def native(fd, queue, replies):
    """Read complete snapshots before exposing a stop to the editor."""
    sites = {}
    rows = []
    frames, world = [], []
    with os.fdopen(fd, encoding="utf-8", errors="replace") as stream:
        for record in stream:
            tag, _, data = record.rstrip("\n").partition("\t")
            if tag == "site":
                index, line, file = data.split("\t", 2)
                sites[os.path.realpath(file), int(line)] = int(index)
            elif tag == "ready":
                queue.put(("ready", sites))
                sites = {}
            elif tag == "stop":
                site, reason, description = data.split("\t", 2)
                frames, world = [], []
            elif tag == "frame":
                line, column, name, file = data.split("\t", 3)
                frames.append(dict(name=name, file=file, line=int(line),
                                   column=int(column), bindings=[]))
            elif tag == "local":
                name, kind, value = data.split("\t", 2)
                frames[-1]["bindings"].append((name, kind, value))
            elif tag == "archetype":
                index, count, name = data.split("\t", 2)
                world.append((name, int(index), int(count)))
            elif tag == "row":
                rows.append(data)
            elif tag == "rows-end":
                replies.put(rows)
                rows = []
            elif tag == "end":
                queue.put(("stop", (int(site), reason, description, frames, world)))
            elif tag != "world":
                name, _, value = tag.strip().partition(" = ")
                world.append((name, None, value))


class Variables:
    """References belong to one suspension. Fetch pages and entity IDs on demand."""

    def __init__(self, fetch):
        self.fetch = fetch
        self.serial = 0
        self.refs = {}

    def reference(self, children):
        self.serial += 1
        self.refs[self.serial] = children
        return self.serial

    def variable(self, name, value, kind, children=None, expression=None):
        if children is None and kind == "entity" and re.fullmatch(r"#[0-9]+", value):
            children = ("entity", value[1:], expression)
        ref = self.reference(children) if children else 0
        item = dict(name=name, value=value, type=kind, variablesReference=ref)
        if expression:
            item["evaluateName"] = expression
        return item

    def entity(self, record, name=None, kind="entity"):
        # Native fields are tab-delimited, with control characters escaped.
        identifier, *parts = record.split("\tcomponent\t")
        components = []
        summaries = [identifier]
        for part in parts:
            component, *entries = part.split("\tfield\t")
            fields, summary = [], []
            prefix = name
            if name and kind == "entity":
                prefix = f"{component}({name})"
            for entry in entries:
                key, field_type, value = entry.split("\t", 2)
                fields.append(self.variable(key, value, field_type,
                                            expression=f"{prefix}.{key}" if prefix else None))
                summary.append(f"{key}={value}")
            detail = " ".join(summary)
            summaries.append((component + " " + detail).rstrip())
            if kind != "entity":
                return self.variable(name, "  ".join(summaries), kind, fields, name)
            components.append(self.variable(component, detail or "tag", component, fields))
        return self.variable(name or identifier, "  ".join(summaries), kind, components, name)

    def local(self, name, kind, value):
        if "\tcomponent\t" in value:
            return self.entity(value, name, kind)
        return self.variable(name, value, kind, expression=name)

    def children(self, ref):
        if not ref:
            return []
        items = self.refs[ref]
        if isinstance(items, tuple):
            if items[0] == "entity":
                records = self.fetch("entity " + items[1])
                if records:
                    entity = self.entity(records[0], items[2])
                    items = self.refs.pop(entity["variablesReference"], [])
                else:
                    items = [self.variable("Status", "No longer live", "entity")]
            else:
                _, arch, start, count = items
                if count <= 20:
                    items = [self.entity(row) for row in self.fetch(f"rows {arch} {start}")]
                else:
                    # Bound both the fan-out and the number of rows per request.
                    size = 20
                    while size * 20 < count:
                        size *= 20
                    items = []
                    for first in range(start, start + count, size):
                        n = min(size, start + count - first)
                        items.append(self.variable(f"[{first}..{first+n-1}]", f"{n} rows",
                                                   "range", ("rows", arch, first, n)))
            self.refs[ref] = items
        return items

    def lookup(self, bindings, expression, depth=0):
        if depth > 16:
            raise ValueError("Too many nested component reads")
        direct = next((v for v in bindings if v["name"] == expression), None)
        if direct:
            return direct
        # Resolve ent-lang component reads such as Position(ball).x and p.x
        # without calling user functions or evaluating arbitrary code.
        match = re.fullmatch(r"([\w.]+)\((.+)\)(?:\.(\w+))?", expression)
        if match:
            component, target, field = match.groups()
            item = self.lookup(bindings, target.strip(), depth + 1)
            if item["type"] != "entity":
                raise ValueError("Component reads require an entity")
            path = [component] + ([field] if field else [])
        else:
            name, *path = expression.split(".")
            item = next((v for v in bindings if v["name"] == name), None)
        for key in path:
            if not item:
                break
            children = self.children(item["variablesReference"])
            matches = [v for v in children if v["name"] == key]
            if not matches:
                matches = [v for v in children if v["name"].endswith("." + key)]
            if len(matches) > 1:
                raise ValueError("Use the module-qualified component name")
            item = matches[0] if matches else None
        if not item:
            raise ValueError("No matching binding, component or field")
        return item


# Conditions are read-only. Parse once when a client updates its breakpoints.
# A component read is a lookup in the paused snapshot, never a function call.
class Condition:
    token = re.compile(r"[A-Za-z_]\w*|#\d+|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|"
                       r"&&|\|\||==|!=|<=|>=|[!.()<>]")
    compare = {"==": operator.eq, "!=": operator.ne, "<": operator.lt,
               "<=": operator.le, ">": operator.gt, ">=": operator.ge}

    def __init__(self, text):
        if len(text) > 1024:
            raise ValueError("Condition exceeds 1024 characters")
        self.tokens = []
        self.pos = 0
        while text:
            match = self.token.match(text)
            if not match:
                raise ValueError(f"Unexpected input: {text[:20]}")
            self.tokens.append(match[0])
            text = text[match.end():].lstrip()
        if len(self.tokens) > 128:
            raise ValueError("Condition exceeds 128 tokens")
        self.root = self.parse()
        if self.peek():
            raise ValueError(f"Unexpected token {self.peek()}")

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else ""

    def take(self, expected=None):
        value = self.peek()
        if not value or (expected and value != expected):
            raise ValueError(f"Expected {expected or 'a value'}")
        self.pos += 1
        return value

    def path(self):
        name = self.take()
        if not name.isidentifier():
            raise ValueError("Expected a binding or field name")
        while self.peek() == ".":
            self.take()
            field = self.take()
            if not field.isidentifier():
                raise ValueError("Expected a field name")
            name += "." + field
        if self.peek() == "(":
            self.take()
            name += "(" + self.path() + ")"
            self.take(")")
            if self.peek() == ".":
                self.take()
                field = self.take()
                if not field.isidentifier():
                    raise ValueError("Expected a field name")
                name += "." + field
        return name

    def parse(self, minimum=1):
        token = self.peek()
        if token == "(":
            self.take()
            node = self.parse()
            self.take(")")
        elif token == "!":
            self.take()
            node = ("!", self.parse(4))
        elif token.isidentifier() and token not in ("true", "false", "none"):
            node = ("read", self.path())
        else:
            node = ("literal", self.scalar(self.take()))
        while True:
            op = self.peek()
            level = 3 if op in self.compare else {"&&": 2, "||": 1}.get(op, 0)
            if level < minimum:
                return node
            self.take()
            node = (op, node, self.parse(level + 1))

    @staticmethod
    def scalar(text):
        if text in ("true", "false"):
            return text == "true"
        if text == "none" or re.fullmatch(r"#\d+", text):
            return text
        if re.fullmatch(r"-?\d+", text):
            return int(text)
        try:
            return float(text)
        except ValueError:
            raise ValueError("Expected a number, boolean or entity") from None

    @staticmethod
    def boolean(value):
        if type(value) is not bool:
            raise ValueError("Expected a boolean condition")
        return value

    def matches(self, tree, bindings):
        # ent-lang rounds a numeric literal to the type of the other operand.
        # Keep the original value of large integers until a conversion is needed.
        def operand(node, other):
            if node[0] != "literal" or type(node[1]) not in (int, float) or other[0] != "read":
                return evaluate(node)
            if tree.lookup(bindings, other[1])["type"] != "f32":
                return node[1]
            try:
                return struct.unpack("f", struct.pack("f", float(node[1])))[0]
            except OverflowError:
                raise ValueError("Numeric literal is outside the f32 range") from None

        def evaluate(node):
            op = node[0]
            if op == "literal":
                return node[1]
            if op == "read":
                v = tree.lookup(bindings, node[1])
                value = v["value"]
                if v["type"] == "entity":
                    value = value.split(" ", 1)[0]
                return self.scalar(value)
            if op == "!":
                return not self.boolean(evaluate(node[1]))
            if op == "&&":
                return self.boolean(evaluate(node[1])) and self.boolean(evaluate(node[2]))
            if op == "||":
                return self.boolean(evaluate(node[1])) or self.boolean(evaluate(node[2]))
            left = operand(node[1], node[2])
            right = operand(node[2], node[1])
            if type(left) in (str, bool) or type(right) in (str, bool):
                if type(left) != type(right) or op not in ("==", "!="):
                    raise ValueError("Booleans and entities require equality comparisons of like types")
            return self.compare[op](left, right)

        return self.boolean(evaluate(self.root))


class Adapter:
    def __init__(self, driver):
        self.driver = driver
        self.queue = Queue()
        self.replies = Queue()
        self.tree = Variables(self.fetch)
        self.seq = 0
        self.process = self.commands = None
        self.config = self.sites = None
        self.configured = self.finished = False
        self.breakpoints = {}
        self.active = {}
        self.next_id = 1
        self.frames, self.world = [], []
        self.line_offset = self.column_offset = 0

    def send(self, **message):
        self.seq += 1
        payload = json.dumps(dict(seq=self.seq, **message)).encode()
        sys.stdout.buffer.write(f"Content-Length: {len(payload)}\r\n\r\n".encode() + payload)
        sys.stdout.buffer.flush()

    def event(self, event, **body):
        self.send(type="event", event=event, body=body)

    def start(self):
        config = self.config
        program = config["program"]
        cwd = config.get("cwd") or os.getcwd()
        program = os.path.abspath(os.path.join(cwd, program))
        if not program.endswith(".ent") or not os.path.isfile(program):
            raise ValueError(f"Expected an ent-lang source file at {program}")
        cmd = [sys.executable, self.driver]
        if config.get("test"):
            cmd += ["test", "--step-into", "--exact", config["test"], program]
            for option in ("seed", "case"):
                if config.get(option) is not None:
                    cmd += ["--" + option, str(config[option])]
        else:
            cmd += ["run", "--debug", program]
        for folder in config.get("include", []):
            cmd += ["-I", folder]
        if not config.get("test") and config.get("args"):
            cmd += ["--", *config["args"]]
        env = dict(os.environ)
        env.update(config.get("env") or {})
        read, write = os.pipe()
        events, report = os.pipe()
        env.update(ENT_DAP_READ=str(read), ENT_DAP_WRITE=str(report))
        try:
            self.process = subprocess.Popen(cmd, cwd=cwd, env=env, pass_fds=(read, report),
                                            start_new_session=True, stdin=subprocess.DEVNULL,
                                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except Exception:
            os.close(write)
            os.close(events)
            raise
        finally:
            os.close(read)
            os.close(report)
        self.commands = os.fdopen(write, "w", encoding="ascii", buffering=1)
        threads = [background(output, self.process.stdout, "stdout", self.queue),
                   background(output, self.process.stderr, "stderr", self.queue),
                   background(native, events, self.queue, self.replies)]

        def wait():
            code = self.process.wait()
            for thread in threads:
                thread.join()
            self.queue.put(("exit", code))

        background(wait)

    def control(self, command):
        self.commands.write(command + "\n")

    def fetch(self, command):
        self.control(command)
        try:
            return self.replies.get(timeout=5)
        except Empty:
            raise ValueError("No response from the paused program") from None

    def snapshot(self, frames, world):
        self.tree.refs.clear()
        self.frames = frames
        for frame in frames:
            frame["bindings"] = [self.tree.local(*item) for item in frame["bindings"]]
            frame["ref"] = self.tree.reference(frame["bindings"])
        self.world = []
        for name, arch, value in world:
            if arch is None:
                item = self.tree.variable(name, value, "world", expression=name)
            else:
                page = ("rows", arch, 0, value) if value else None
                item = self.tree.variable(name, f"{value} entities", "archetype", page)
            self.world.append(item)
        self.world_ref = self.tree.reference(self.world)

    def verify(self, file, point):
        location = file, point["line"] + self.line_offset
        valid = self.sites is not None and location in self.sites
        result = dict(id=point["id"], line=point["line"], verified=valid)
        if not valid:
            result["message"] = ("Waiting for compilation" if self.sites is None
                                 else "No executable statement at this line")
        return result

    def sync(self, notify=False):
        if self.sites is None:
            return
        self.active.clear()
        self.control("reset")
        for file, points in self.breakpoints.items():
            for point in points:
                bp = self.verify(file, point)
                if bp["verified"]:
                    index = self.sites[file, bp["line"] + self.line_offset]
                    self.active.setdefault(index, []).append(point)
                    self.control(f"enable {index}")
                if notify:
                    self.event("breakpoint", reason="changed", breakpoint=bp)

    def stopped(self, site, reason, description, frames, world):
        self.snapshot(frames, world)
        hits = []
        for point in self.active.get(site, []):
            condition = point["condition"]
            try:
                if condition and not condition.matches(self.tree, frames[0]["bindings"] + self.world):
                    continue
            except ValueError as exc:
                description = f"Breakpoint {point['id']} condition: {exc}"
                self.event("output", category="stderr", output=description + "\n")
            hits.append(point["id"])
        if hits:
            reason = "breakpoint"
        if not reason:
            self.frames, self.world = [], []
            self.tree.refs.clear()
            self.control("skip")
            return
        self.event("stopped", reason=reason, description=description, hitBreakpointIds=hits,
                   threadId=1, allThreadsStopped=True)

    def request(self, command, args):
        if command == "initialize":
            self.line_offset = int(not args.get("linesStartAt1", True))
            self.column_offset = int(not args.get("columnsStartAt1", True))
            return dict(supportsConfigurationDoneRequest=True, supportsTerminateRequest=True,
                        supportsConditionalBreakpoints=True,
                        supportsEvaluateForHovers=True, supportsBreakpointLocationsRequest=True,
                        supportsLoadedSourcesRequest=True, exceptionBreakpointFilters=[])
        if command == "launch":
            if self.config is not None:
                raise ValueError("A session is already running")
            self.config = args
        elif command == "configurationDone":
            self.configured = True
        elif command == "setBreakpoints":
            file = os.path.realpath(args["source"]["path"])
            points = []
            result = []
            for item in args.get("breakpoints", []):
                point = dict(id=self.next_id, line=item["line"])
                self.next_id += 1
                try:
                    if item.get("hitCondition") or item.get("logMessage"):
                        raise ValueError("Hit counts and logpoints are unsupported")
                    text = (item.get("condition") or "").strip()
                    condition = Condition(text) if text else None
                except ValueError as exc:
                    result.append(dict(point, verified=False, message=str(exc)))
                else:
                    point["condition"] = condition
                    points.append(point)
                    result.append(self.verify(file, point))
            self.breakpoints[file] = points
            self.sync()
            return dict(breakpoints=result)
        elif command == "breakpointLocations":
            file = os.path.realpath(args["source"]["path"])
            start = args["line"]
            return dict(breakpoints=[dict(line=n-self.line_offset) for path, n in self.sites or {}
                                     if file == path and start <= n-self.line_offset <= args.get("endLine", start)])
        elif command == "loadedSources":
            return dict(sources=[dict(path=f, name=os.path.basename(f))
                                 for f in sorted({p for p, _ in self.sites or {}})])
        elif command == "threads":
            return dict(threads=[dict(id=1, name="ent-lang")])
        elif command == "stackTrace":
            frames = [dict(id=i, name=f["name"], line=f["line"] - self.line_offset,
                           column=f["column"] - self.column_offset,
                           source=dict(path=f["file"], name=Path(f["file"]).name))
                      for i, f in enumerate(self.frames, 1)]
            start = args.get("startFrame", 0)
            return dict(stackFrames=frames[start:start+(args.get("levels") or len(frames))],
                        totalFrames=len(frames))
        elif command == "scopes":
            index = args["frameId"]
            if not 1 <= index <= len(self.frames):
                raise ValueError("Unknown frame")
            return dict(scopes=[dict(name="Locals", presentationHint="locals",
                                     variablesReference=self.frames[index-1]["ref"], expensive=False),
                                dict(name="World", variablesReference=self.world_ref, expensive=False)])
        elif command == "variables":
            ref = args["variablesReference"]
            if ref not in self.tree.refs:
                raise ValueError("Unknown or expired variable reference")
            values = self.tree.children(ref)
            start = args.get("start", 0)
            count = args.get("count") or len(values)
            return dict(variables=values[start:start+count])
        elif command == "evaluate":
            index = args.get("frameId", 1)
            if not 1 <= index <= len(self.frames):
                raise ValueError("Unknown frame")
            bindings = self.frames[index-1]["bindings"] + self.world
            v = self.tree.lookup(bindings, args["expression"].strip())
            return dict(result=v["value"], type=v["type"], variablesReference=v["variablesReference"])
        elif command in ("continue", "stepIn", "stepOut", "next"):
            if not self.frames:
                raise ValueError("The program is not stopped")
            self.frames, self.world = [], []
            self.tree.refs.clear()
            self.control(command)
            return dict(allThreadsContinued=True) if command == "continue" else {}
        elif command == "pause":
            if not self.commands or self.frames:
                raise ValueError("No running target")
            self.control("pause")
        elif command == "setExceptionBreakpoints":
            return dict(breakpoints=[])
        elif command not in ("terminate", "disconnect"):
            raise ValueError(f"Unsupported request {command}")
        return {}

    def close(self):
        if self.process and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
            except ProcessLookupError:
                pass
        if self.commands:
            self.commands.close()

    def loop(self):
        background(requests, os.fdopen(os.dup(sys.stdin.fileno()), "rb"), self.queue)
        while True:
            kind, data = self.queue.get()
            if kind == "closed":
                return
            if kind == "output":
                self.event("output", **data)
            elif kind == "exit":
                self.event("exited", exitCode=data)
                self.event("terminated")
                self.finished = True
                self.sites = None
            elif kind == "ready":
                self.sites = data
                self.sync(True)
                self.control("entry" if self.config.get("stopOnEntry") else "continue")
            elif kind == "stop":
                self.stopped(*data)
            elif kind == "request":
                command = data["command"]
                reply = dict(type="response", command=command, request_seq=data["seq"])
                try:
                    body = self.request(command, data.get("arguments") or {})
                except (KeyError, ValueError, TypeError, OSError) as exc:
                    self.send(**reply, success=False, message=str(exc))
                    continue
                self.send(**reply, success=True, body=body)
                if command == "initialize":
                    self.event("initialized")
                elif command in ("terminate", "disconnect"):
                    if not self.finished:
                        self.event("terminated")
                    return
                elif self.config is not None and self.configured and not self.process:
                    try:
                        self.start()
                    except (KeyError, ValueError, TypeError, OSError) as exc:
                        self.event("output", category="stderr", output=f"ent dap: {exc}\n")
                        self.event("terminated")
                        return


def serve(driver):
    adapter = Adapter(driver)
    try:
        adapter.loop()
    finally:
        adapter.close()
