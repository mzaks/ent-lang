#!/usr/bin/env python3
"""Makes a circuit ready for the analog simulator and its references.

  examples/analog/prepare.py divider rc_step ...     or: prepare.py all
  examples/analog/prepare.py path/to/some.cir

For each circuit named (a SPICE netlist in examples/analog/circuits, or
in build/analog/sources where crossbar.py writes them, or any path) it
reads the netlist, makes it flat, and writes into
build/analog/circuits/<name>/:

  circuit.net   the flat netlist the model reads (spec section 4)
  circuit.cir   the same circuit for ngspice

Both come from the one flat circuit, so the model and ngspice simulate
the same elements with the same numbers. (The deck for Xyce comes with
milestone M5, when Xyce is there.)

What is read, of SPICE: a title line; `*` comments, `;` after a line,
`+` going on with the line before; resistors R, capacitors C (with
IC=), voltage and current sources V and I (a DC value, and SIN, PULSE
or PWL), memristors written `X<name> a b <model> name=value ...`, where
the model is one of examples/analog/models/*.va, and subcircuits
(`.subckt` ... `.ends`, `X<name> nodes... <subckt>`), which are made
flat; `.op`, `.tran tstep tstop [tstart [tmax]]`, `.ic v(node)=value`
(held in the operating point a run in time starts from, then let go),
`.options vntol=` (the others the run's), and what goes into the
waves, `.print`, `.probe` or `.save` with v(node), v(a,b) is not done,
i(device), and w(X...), a memristor's state (the model's alone: the
references' decks have a column of 0 for it). Numbers may have SPICE's suffixes (k, meg, u, n, ...);
in circuit.net they are plain, as many digits as it takes for the same
f64.

Says for each circuit how many nodes, devices and probes it has.
"""

import decimal
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CIRCUITS = os.path.join(HERE, "circuits")
SOURCES = os.path.join(ROOT, "build", "analog", "sources")
OUT = os.path.join(ROOT, "build", "analog", "circuits")
MODELS = os.path.join(HERE, "models")

# (Powers of ten, so that 10u is the f64 nearest to 1e-5, as written.)
SCALE = [("meg", 6), ("mil", None), ("t", 12), ("g", 9), ("k", 3), ("m", -3), ("u", -6),
         ("n", -9), ("p", -12), ("f", -15), ("a", -18)]


class Wrong(Exception):
    pass


def value(word):
    """A SPICE number: 2k, 10meg, 1.5u, 3e-9F, 100ohm."""
    found = re.fullmatch(r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)([a-zA-Z]*)", word)
    if not found:
        raise Wrong(f"'{word}' is no number")
    number, rest = decimal.Decimal(found.group(1)), found.group(2).lower()
    for suffix, power in SCALE:
        if rest.startswith(suffix):
            return float(number * decimal.Decimal("25.4e-6")) if power is None else \
                float(number.scaleb(power))
    return float(number)


def text(number):
    """A number as few digits as give the same f64."""
    return repr(float(number)) if number != int(number) or abs(number) >= 1e16 else \
        str(int(number))


def parameters(model):
    """A memristor model's parameters, in the order its .va declares them."""
    path = os.path.join(MODELS, model + ".va")
    if not os.path.isfile(path):
        return None
    with open(path) as file:
        found = re.findall(r"^\s*parameter\s+(?:real|integer)\s+(\w+)\s*=\s*([^\s;]+)",
                           file.read(), re.M)
    if not found or found[-1][0] != "w0":
        raise Wrong(f"{path}: the last parameter is to be w0")
    return [(name, value(default)) for name, default in found]


def model_ports(model):
    """How many nodes a memristor model's module has: two, and a third for
    one whose state moves with a control node (models/prune.va)."""
    with open(os.path.join(MODELS, model + ".va")) as file:
        found = re.search(r"^\s*module\s+\w+\s*\(([^)]*)\)", file.read(), re.M)
    return len(found.group(1).split(","))


def lines_of(path):
    """The netlist's lines, comments gone and continued lines joined."""
    with open(path) as file:
        raw = file.read().split("\n")
    lines = []
    for number, line in enumerate(raw[1:], 2):
        line = line.split(";")[0].rstrip()
        if not line.strip() or line.lstrip().startswith("*"):
            continue
        if line.lstrip().startswith("+"):
            if not lines:
                raise Wrong(f"line {number}: '+' with no line before")
            lines[-1] = (lines[-1][0], lines[-1][1] + " " + line.lstrip()[1:])
        else:
            lines.append((number, line.strip()))
    return lines


def words(line):
    """A line's words: brackets and commas apart, name=value kept whole."""
    line = re.sub(r"\s*=\s*", "=", line.replace(",", " "))
    return re.sub(r"[()]", " ", line).split()


class Circuit:
    def __init__(self, path):
        self.path = path
        self.nodes = {"0": 0}
        self.names = ["0"]
        self.devices = []     # (kind, name, a, b, numbers)
        self.named = {}
        self.probes = []
        self.tran = None
        self.op = False
        self.vntol = None     # .options vntol=: the most a node may be off
        self.ics = []         # .ic v(name)=value: (name, value)
        self.subckts = {}
        lines = lines_of(path)
        self.collect(lines)
        self.read([line for line in lines if line], "", {})

    def node(self, name, prefix, ports):
        name = name.lower()
        if name in ("0", "gnd"):
            return 0
        if name in ports:
            return ports[name]
        name = prefix + name
        if name not in self.nodes:
            self.nodes[name] = len(self.names)
            self.names.append(name)
        return self.nodes[name]

    def collect(self, lines):
        """The subcircuits, taken out of the lines."""
        inside = None
        for at, (number, line) in enumerate(lines):
            first = line.split()[0].lower()
            if first == ".subckt":
                if inside:
                    raise Wrong(f"line {number}: a .subckt inside another")
                parts = line.split()
                inside = parts[1].lower()
                self.subckts[inside] = ([p.lower() for p in parts[2:]], [])
                lines[at] = None
            elif first == ".ends":
                inside = None
                lines[at] = None
            elif inside:
                self.subckts[inside][1].append((number, line))
                lines[at] = None

    def read(self, lines, prefix, ports):
        for number, line in lines:
            try:
                self.line(line, prefix, ports)
            except Wrong as wrong:
                raise Wrong(f"{self.path}, line {number}: {wrong}")

    def add(self, kind, name, a, b, numbers):
        if name.lower() in self.named:
            raise Wrong(f"a second device named {name}")
        self.named[name.lower()] = len(self.devices)
        self.devices.append((kind, name, a, b, numbers))

    def line(self, line, prefix, ports):
        parts = words(line)
        first = parts[0].lower()
        if first.startswith("."):
            self.control(first, parts[1:], prefix, line)
            return
        kind = first[0]
        name = prefix + parts[0]
        if kind in "rc":
            if len(parts) < 4:
                raise Wrong("an R or C needs two nodes and a value")
            a, b = self.node(parts[1], prefix, ports), self.node(parts[2], prefix, ports)
            amount = value(parts[3])
            if kind == "r":
                if amount <= 0:
                    raise Wrong("a resistor of no resistance")
                self.add("R", name, a, b, [amount])
            else:
                start = 0.0
                for word in parts[4:]:
                    if word.lower().startswith("ic="):
                        start = value(word[3:])
                self.add("C", name, a, b, [amount, start])
        elif kind in "vi":
            a, b = self.node(parts[1], prefix, ports), self.node(parts[2], prefix, ports)
            self.add(kind.upper(), name, a, b, self.wave(parts[3:]))
        elif kind == "x":
            self.instance(parts, name, prefix, ports)
        else:
            raise Wrong(f"an element '{parts[0]}', which is not done")

    def wave(self, parts):
        """A source's waveform: its kind and its numbers, defaults filled in."""
        dc, shape, numbers, at = 0.0, "dc", [], 0
        while at < len(parts):
            word = parts[at].lower()
            if word == "dc":
                dc, at = value(parts[at + 1]), at + 2
            elif word in ("sin", "pulse", "pwl"):
                shape, numbers = word, [value(p) for p in parts[at + 1:]]
                at = len(parts)
            elif word in ("ac",):
                raise Wrong("AC sources are not done")
            else:
                dc, at = value(parts[at]), at + 1
        if shape == "dc":
            return ["dc", dc]
        return [shape, numbers]

    def instance(self, parts, name, prefix, ports):
        settings = [p for p in parts[1:] if "=" in p]
        rest = [p for p in parts[1:] if "=" not in p]
        what = rest[-1].lower()
        if what in self.subckts:
            inner, body = self.subckts[what]
            if len(rest) - 1 != len(inner):
                raise Wrong(f"{what} has {len(inner)} ports, given {len(rest) - 1}")
            joined = {port: self.node(node, prefix, ports) for port, node in zip(inner, rest)}
            self.read(body, name.lower() + ".", joined)
            return
        declared = parameters(what)
        if declared is None:
            raise Wrong(f"'{what}' is no subcircuit and no model in {MODELS}")
        count = model_ports(what)
        if len(rest) != count + 1:
            raise Wrong(f"a memristor of {what} has {count} nodes")
        given = {}
        for setting in settings:
            key, _, amount = setting.partition("=")
            given[key.lower()] = value(amount)
        names = [n.lower() for n, _ in declared]
        unknown = set(given) - set(names)
        if unknown:
            raise Wrong(f"{what} has no parameter {', '.join(sorted(unknown))}")
        numbers = [given.get(n.lower(), default) for n, default in declared]
        controls = [self.node(node, prefix, ports) for node in rest[2:count]]
        self.add("M", name, self.node(rest[0], prefix, ports), self.node(rest[1], prefix, ports),
                 [what, numbers, controls])

    def control(self, first, parts, prefix, line):
        if prefix and first not in (".model",):
            raise Wrong(f"{first} inside a subcircuit")
        if first == ".tran":
            numbers = [value(p) for p in parts if "=" not in p and p.lower() != "uic"]
            if len(numbers) < 2:
                raise Wrong(".tran needs a step and a stop")
            if len(numbers) > 2 and numbers[2] != 0:
                raise Wrong(".tran from a later start is not done")
            self.tran = (numbers[0], numbers[1], numbers[3] if len(numbers) > 3 else None)
        elif first == ".op":
            self.op = True
        elif first in (".print", ".probe", ".save"):
            for kind, what in re.findall(r"\b([vViIwW])\s*\(([^)]*)\)", line):
                self.probes.append((kind.lower(), " ".join(what.replace(",", " ").split())))
        elif first == ".ic":
            # (The voltages some nodes are held at in the operating point
            # a run in time starts from; then let go, as SPICE does
            # without uic.)
            found = re.findall(r"\bv\s*\(\s*([^)\s]+)\s*\)\s*=\s*([^\s]+)", line, re.I)
            if not found:
                raise Wrong(".ic gives no v(node)=value")
            self.ics += [(name.lower(), value(amount)) for name, amount in found]
        elif first in (".options", ".option"):
            # (vntol, kept: a circuit that grows away from where it was
            # wants it tighter than the run's; the others are the run's.)
            for setting in parts:
                key, _, amount = setting.partition("=")
                if key.lower() == "vntol" and amount:
                    self.vntol = value(amount)
        elif first in (".end", ".model"):
            pass
        else:
            raise Wrong(f"{first}, which is not done")

    def shorted(self):
        """Every source of 0 V DC whose current is not probed made one node
        of its two (a via of a power grid): the node it holds is the other.
        Ground stays ground; the nodes are numbered anew in their order,
        and `self.merged` says, of each name that is gone, its node."""
        probed = {what.lower() for kind, what in self.probes if kind == "i"}
        root = list(range(len(self.names)))

        def find(k):
            while root[k] != k:
                root[k] = root[root[k]]
                k = root[k]
            return k
        kept, dropped = [], []
        for device in self.devices:
            kind, name, a, b, numbers = device
            if kind == "V" and numbers == ["dc", 0.0] and name.lower() not in probed:
                ra, rb = find(a), find(b)
                if ra != rb:
                    root[max(ra, rb)] = min(ra, rb)
                    dropped.append((a, b))
                    continue
            kept.append(device)
        self.merged = {}
        self.whole = self.restored = None
        if len(kept) == len(self.devices):
            return
        number = {}
        names = []
        for k, name in enumerate(self.names):
            if find(k) == k:
                number[k] = len(names)
                names.append(name)
        for k, name in enumerate(self.names):
            if find(k) != k:
                self.merged[name] = number[find(k)]
        # (ngspice is given the circuit as it was: at tight tolerances its
        # steps shrink to nothing where a device switches in a crossbar
        # whose rows held at 0 V are made ground, 600 s where with the
        # sources it takes 2. A node that is gone is numbered after the
        # others, and its source is put back.)
        whole = dict(number)
        for k in range(len(self.names)):
            if find(k) != k:
                whole[k] = len(whole)
        self.whole = [(whole[a], whole[b]) for _, _, a, b, _ in kept]
        self.whole_controls = [[whole[c] for c in numbers[2]] if kind == "M" else []
                               for kind, _, _, _, numbers in kept]
        self.restored = [(whole[a], whole[b]) for a, b in dropped]
        self.nodes = {name: number[find(k)] for k, name in enumerate(self.names)}
        self.names = names
        self.devices = [(kind, name, number[find(a)], number[find(b)],
                         [numbers[0], numbers[1], [number[find(c)] for c in numbers[2]]]
                         if kind == "M" else numbers)
                        for kind, name, a, b, numbers in kept]
        self.named = {name.lower(): k for k, (_, name, _, _, _) in enumerate(self.devices)}

    def settle(self):
        """What can only be worked out with the whole circuit: the probes,
        and the waveforms' defaults that SPICE takes from the .tran."""
        self.shorted()
        # (A circuit with nothing to print and no time, a power grid, shows
        # every node: its operating point is what it is for.)
        if not self.probes and not self.tran:
            self.probes = [("v", name) for name in self.names[1:]]
        probes = []
        for kind, what in self.probes:
            what = what.lower()
            if kind == "v":
                if " " in what:
                    raise Wrong(f"{self.path}: v(a,b) is not done; probe the two nodes")
                if what not in self.nodes and what not in ("0", "gnd"):
                    raise Wrong(f"{self.path}: no node '{what}' to probe")
                probes.append(("v", self.nodes.get(what, 0)))
            else:
                if what not in self.named:
                    raise Wrong(f"{self.path}: no device '{what}' to probe")
                if kind == "w" and self.devices[self.named[what]][0] != "M":
                    raise Wrong(f"{self.path}: '{what}' has no state to probe")
                probes.append((kind, self.named[what]))
        self.settled = probes
        self.initial = []
        for name, amount in self.ics:
            if name not in self.nodes:
                raise Wrong(f"{self.path}: no node '{name}' for .ic")
            self.initial.append((self.nodes[name], amount))
        step, stop = (self.tran[0], self.tran[1]) if self.tran else (1.0, 1.0)
        for index, (kind, name, a, b, numbers) in enumerate(self.devices):
            if kind in "VI" and numbers[0] == "sin":
                given = numbers[1]
                if len(given) < 2:
                    raise Wrong(f"{self.path}: {name}: SIN needs an offset and an amplitude")
                full = given + [1 / stop, 0.0, 0.0, 0.0][len(given) - 2:]
                self.devices[index] = (kind, name, a, b, ["sin", full[:6]])
            elif kind in "VI" and numbers[0] == "pulse":
                given = numbers[1]
                if len(given) < 2:
                    raise Wrong(f"{self.path}: {name}: PULSE needs two values")
                full = given + [0.0, step, step, stop, stop][len(given) - 2:]
                self.devices[index] = (kind, name, a, b, ["pulse", full[:7]])
            elif kind in "VI" and numbers[0] == "pwl":
                given = numbers[1]
                if len(given) < 2 or len(given) % 2:
                    raise Wrong(f"{self.path}: {name}: PWL needs pairs of time and value")
                times = given[0::2]
                if any(b <= a for a, b in zip(times, times[1:])):
                    raise Wrong(f"{self.path}: {name}: PWL's times are to rise")

    # --- writing -------------------------------------------------------

    def flat(self):
        lines = ["analog 1",
                 f"nodes {len(self.names)} devices {len(self.devices)} probes {len(self.settled)}"]
        lines += [f"node {index} {name}" for index, name in enumerate(self.names)]
        for kind, name, a, b, numbers in self.devices:
            if kind in "RC":
                lines.append(f"{kind} {a} {b} " + " ".join(text(n) for n in numbers))
            elif kind in "VI":
                shape, given = numbers
                if shape == "dc":
                    lines.append(f"{kind} {a} {b} dc {text(given)}")
                elif shape == "pwl":
                    lines.append(f"{kind} {a} {b} pwl {len(given) // 2} " +
                                 " ".join(text(n) for n in given))
                else:
                    lines.append(f"{kind} {a} {b} {shape} " + " ".join(text(n) for n in given))
            else:
                model, given, controls = numbers
                lines.append(f"M {a} {b} {model} " + " ".join(str(c) for c in controls) +
                             (" " if controls else "") + " ".join(text(n) for n in given))
        lines += [f"probe {kind} {which}" for kind, which in self.settled]
        lines += [f"ic {node} {text(amount)}" for node, amount in self.initial if node]
        if self.vntol:
            lines.append(f"vntol {text(self.vntol)}")
        if self.op:
            lines.append("op")
        if self.tran:
            step, stop, most = self.tran
            lines.append(f"tran {text(step)} {text(stop)}" + (f" {text(most)}" if most else ""))
        return "\n".join(lines) + "\n"

    def spice(self, title):
        """The flat circuit for ngspice: every device by the name the flat
        netlist's order gives it, every node by its number."""
        lines = [title]
        models = {}
        for index, (kind, name, a, b, numbers) in enumerate(self.devices):
            if self.whole:
                a, b = self.whole[index]
            if kind in "RC":
                lines.append(f"{kind}{index} {a} {b} {text(numbers[0])}" +
                             (f" IC={text(numbers[1])}" if kind == "C" else ""))
            elif kind in "VI":
                shape, given = numbers
                body = f"DC {text(given)}" if shape == "dc" else \
                    shape.upper() + "(" + " ".join(text(n) for n in given) + ")"
                lines.append(f"{kind}{index} {a} {b} {body}")
            else:
                model, given, controls = numbers
                if self.whole:
                    controls = self.whole_controls[index]
                names = [n for n, _ in parameters(model)]
                key = (model, tuple(given))
                if key not in models:
                    models[key] = f"{model}_{len(models)}"
                    lines.append(f".model {models[key]} {model} " +
                                 " ".join(f"{n}={text(v)}" for n, v in zip(names, given)))
                lines.append(f"N{index} {a} {b} " + "".join(f"{c} " for c in controls) +
                             models[key])
        for index, (a, b) in enumerate(self.restored or []):
            lines.append(f"VS{index} {a} {b} DC 0")
        if self.initial:
            lines.append(".ic " + " ".join(f"v({node})={text(amount)}"
                                          for node, amount in self.initial if node))
        if self.op:
            lines.append(".op")
        if self.tran:
            step, stop, most = self.tran
            lines.append(f".tran {text(step)} {text(stop)}" + (f" 0 {text(most)}" if most else ""))
        # (A source's current is i(V3); any other device's ngspice keeps only
        # with savecurrents, as @r5[i], from a to b.)
        # (A memristor's state, w(X1), is the model's alone: a column of 0.)
        shown = [f"v({which})" if kind == "v" else "v(0)" if kind == "w" else
                 f"i({self.devices[which][0]}{which})" if self.devices[which][0] in "VI" else
                 f"@{self.devices[which][0].lower()}{which}[i]"
                 for kind, which in self.settled]
        if any(name.startswith("@") for name in shown):
            lines.append(".options savecurrents")
        lines.append(".control")
        if models:
            for model in sorted({model for model, _ in models}):
                lines.append(f"pre_osdi {model}.osdi")
        lines.append("run")
        if shown:
            lines.append("set wr_singlescale")
            lines.append("set wr_vecnames")
            lines.append("option numdgt=17")
            lines.append("wrdata spice.txt " + " ".join(shown))
        lines.append(".endc")
        lines.append(".end")
        return "\n".join(lines) + "\n"


    def xyce(self, title):
        """The flat circuit for Xyce, where it can run it: every memristor
        of a model Xyce has built in (XYCE_MODELS: of ours, Yakopcic's, its
        level 3; it has no Biolek and no VTEAM), with the same numbers; and
        either a `tran`, or a voltage source of DC whose sweep over its one
        value is the operating point (Xyce writes an `.op` to its log only).
        None where it cannot. The waves go to xyce.txt: a line for each
        time point, the time (at an operating point nothing) and the probes."""
        if any(kind == "M" and numbers[0] not in XYCE_MODELS
               for kind, _, _, _, numbers in self.devices):
            return None
        lines = [title]
        models = {}
        swept = None
        for index, (kind, name, a, b, numbers) in enumerate(self.devices):
            if kind in "RC":
                # (A capacitor's IC= is not used, here as in the model.)
                lines.append(f"{kind}{index} {a} {b} {text(numbers[0])}")
            elif kind in "VI":
                shape, given = numbers
                body = f"DC {text(given)}" if shape == "dc" else \
                    shape.upper() + "(" + " ".join(text(n) for n in given) + ")"
                lines.append(f"{kind}{index} {a} {b} {body}")
                if swept is None and kind == "V" and shape == "dc":
                    swept = (index, given)
            else:
                model, given = numbers[:2]
                level, names, state = XYCE_MODELS[model]
                values = dict(zip([n for n, _ in parameters(model)], given))
                key = (model, tuple(given[:-1]))
                if key not in models:
                    models[key] = f"{model}_{len(models)}"
                    lines.append(f".model {models[key]} memristor level={level} " +
                                 " ".join(f"{n}={text(values[n])}" for n in names))
                lines.append(f"YMEMRISTOR N{index} {a} {b} {models[key]} "
                             f"{state}={text(values['w0'])}")
        if self.tran:
            step, stop, most = self.tran
            lines.append(f".tran {text(step)} {text(stop)}" + (f" 0 {text(most)}" if most else ""))
            analysis = "tran"
        elif swept is not None:
            index, level_ = swept
            lines.append(f".dc V{index} {text(level_)} {text(level_)} 1")
            analysis = "dc"
        else:
            return None
        shown = [f"v({which})" if kind == "v" else "v(0)" if kind == "w" else
                 f"i(ymemristor!n{which})" if self.devices[which][0] == "M" else
                 f"i({self.devices[which][0]}{which})"
                 for kind, which in self.settled]
        lines.append(f".print {analysis} format=noindex precision=17 file=xyce.txt " +
                     " ".join(shown))
        lines.append(".end")
        return "\n".join(lines) + "\n"


# Of our models, those Xyce has built in: its memristor level, the
# parameters it is given (its names are ours, case aside), and the
# instance parameter that is our w0. (Xyce's Yakopcic is ours, its
# thresholds Vp and Vn both above 0 as ours: the 100 Hz circuit
# memristor_yakopcic comes out 1.4e-5 of the range off ngspice's.)
XYCE_MODELS = {
    "yakopcic": (3, ["a1", "a2", "b", "Ap", "An", "Vp", "Vn", "xp", "xn", "alphap", "alphan",
                     "eta"], "xo"),
}


def found():
    """Every circuit there is: its name and its file."""
    circuits = {}
    for folder in (CIRCUITS, SOURCES):
        if os.path.isdir(folder):
            for file in sorted(os.listdir(folder)):
                if file.endswith(".cir"):
                    circuits[file[:-4]] = os.path.join(folder, file)
    return circuits


def prepare(name, path):
    with open(path) as file:
        title = file.readline().strip()
    circuit = Circuit(path)
    circuit.settle()
    folder = os.path.join(OUT, name)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "circuit.net"), "w") as file:
        file.write(circuit.flat())
    with open(os.path.join(folder, "circuit.cir"), "w") as file:
        file.write(circuit.spice(title))
    deck = circuit.xyce(title)
    xyce = os.path.join(folder, "circuit.xyce")
    if deck:
        with open(xyce, "w") as file:
            file.write(deck)
    elif os.path.exists(xyce):
        os.remove(xyce)
    merged = os.path.join(folder, "merged.txt")
    if circuit.merged:
        with open(merged, "w") as file:
            file.writelines(f"{name} {node}\n" for name, node in circuit.merged.items())
    elif os.path.exists(merged):
        os.remove(merged)
    print(f"{name}: {len(circuit.names)} nodes, {len(circuit.devices)} devices, "
          f"{len(circuit.settled)} probes" +
          (f" ({len(circuit.merged)} nodes merged by sources of 0 V)" if circuit.merged else ""))


def main():
    names = sys.argv[1:]
    circuits = found()
    if names == ["all"]:
        names = list(circuits)
    if not names:
        sys.exit(__doc__)
    for name in names:
        path = circuits.get(name)
        if path is None and os.path.isfile(name):
            path, name = name, os.path.splitext(os.path.basename(name))[0]
        if path is None:
            sys.exit(f"no circuit '{name}'")
        try:
            prepare(name, path)
        except Wrong as wrong:
            sys.exit(str(wrong))
    return 0


if __name__ == "__main__":
    sys.exit(main())
