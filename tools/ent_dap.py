"""Debug Adapter Protocol for serial native Ent programs and test cases."""

import codecs
import json
import os
from pathlib import Path
from queue import Queue
import signal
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


def native(fd, queue):
    """Read complete snapshots before exposing a stop to the editor."""
    sites = {}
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
                reason, _, description = data.partition("\t")
                frames, world = [], []
            elif tag == "frame":
                line, column, name, file = data.split("\t", 3)
                frames.append(dict(name=name, file=file, line=int(line),
                                   column=int(column), bindings=[]))
            elif tag == "local":
                name, kind, value = data.split("\t", 2)
                frames[-1]["bindings"].append(dict(name=name, type=kind, value=value,
                                                   evaluateName=name, variablesReference=0))
            elif tag == "end":
                queue.put(("stop", (reason, description, frames, world)))
            elif tag != "world":
                name, sep, value = tag.strip().partition(" = ")
                if not sep:
                    count, _, name = name.partition("] ")
                    value = count.lstrip("[") + " entities"
                world.append(dict(name=name, value=value, variablesReference=0))


class Adapter:
    def __init__(self, driver):
        self.driver = driver
        self.queue = Queue()
        self.seq = 0
        self.process = self.commands = None
        self.config = self.sites = None
        self.configured = self.finished = False
        self.breakpoints = {}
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
            raise ValueError(f"Expected an Ent source file at {program}")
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
                   background(native, events, self.queue)]

        def wait():
            code = self.process.wait()
            for thread in threads:
                thread.join()
            self.queue.put(("exit", code))

        background(wait)

    def control(self, command):
        self.commands.write(command + "\n")

    def verify(self, file, point):
        location = file, point["line"] + self.line_offset
        valid = self.sites is not None and location in self.sites
        result = dict(point, verified=valid)
        if not valid:
            result["message"] = ("Waiting for compilation" if self.sites is None
                                 else "No executable statement at this line")
        return result

    def sync(self, notify=False):
        if self.sites is None:
            return
        self.control("reset")
        for file, points in self.breakpoints.items():
            for point in points:
                bp = self.verify(file, point)
                if bp["verified"]:
                    self.control(f'enable {self.sites[file, bp["line"] + self.line_offset]}')
                if notify:
                    self.event("breakpoint", reason="changed", breakpoint=bp)

    def request(self, command, args):
        if command == "initialize":
            self.line_offset = int(not args.get("linesStartAt1", True))
            self.column_offset = int(not args.get("columnsStartAt1", True))
            return dict(supportsConfigurationDoneRequest=True, supportsTerminateRequest=True,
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
                if any(item.get(k) for k in ("condition", "hitCondition", "logMessage")):
                    result.append(dict(point, verified=False, message="Only line breakpoints are supported"))
                else:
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
            return dict(threads=[dict(id=1, name="Ent")])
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
                                     variablesReference=index, expensive=False),
                                dict(name="World", variablesReference=len(self.frames)+1, expensive=False)])
        elif command == "variables":
            ref = args["variablesReference"]
            if 1 <= ref <= len(self.frames):
                return dict(variables=self.frames[ref-1]["bindings"])
            if self.frames and ref == len(self.frames)+1:
                return dict(variables=self.world)
            raise ValueError("Unknown scope")
        elif command == "evaluate":
            index = args.get("frameId", 1)
            if 1 <= index <= len(self.frames):
                for v in self.frames[index-1]["bindings"] + self.world:
                    if v["name"] == args["expression"].strip():
                        return dict(result=v["value"], type=v.get("type", ""), variablesReference=0)
            raise ValueError("Use a visible binding or world value name")
        elif command in ("continue", "stepIn", "stepOut", "next"):
            if not self.frames:
                raise ValueError("The program is not stopped")
            self.frames, self.world = [], []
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
                reason, description, self.frames, self.world = data
                self.event("stopped", reason=reason, description=description,
                           threadId=1, allThreadsStopped=True)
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
