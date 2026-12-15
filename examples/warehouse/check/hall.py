"""What the tools here share: running the warehouse program and reading
what it says."""
import re
import subprocess

FIELDS = ("n", "x", "y", "tx", "ty", "task", "wait", "battery", "jobs",
          "idle", "want", "heading")


class Run:
    """What one run of the program said: its lines, the hall, the robots
    (where it was asked to dump them) and the frames' hashes it said."""

    def __init__(self, out):
        self.out = out
        hall = re.search(r"(\d+) robots, (\d+) aisles of (\d+), seed (-?\d+), "
                         r"rings of (\d+): (\d+) frames", out)
        if not hall:
            raise SystemExit("the warehouse program said:\n" + out)
        self.robots_count, aisles, deep, self.seed, self.ring, self.frames = (
            int(v) for v in hall.groups())
        self.width = 3 * (aisles - 1) + 1
        self.rows = deep + 4
        stuck = re.search(r"stuck: (\d+) robots, the first at frame (\d+)", out)
        self.stuck = (int(stuck.group(1)), int(stuck.group(2))) if stuck else None
        self.digest = re.search(r"digest (\d+)\n", out).group(1)
        self.hashes = {int(f): h for f, h in
                       re.findall(r"frame (\d+): hash (\d+)", out)}
        self.robots = {}
        for line in out.splitlines():
            if line.startswith("robot "):
                robot = dict(zip(FIELDS, (int(v) for v in line.split()[1:])))
                self.robots[robot["n"]] = robot

    def at(self):
        """The robot on each tile."""
        return {(r["x"], r["y"]): r for r in self.robots.values()}

    def wanted(self, robot):
        """The tile a robot is headed for, whether or not it may go this
        frame (one broken down still stands in the way): (x, y), or
        None."""
        want = robot["heading"]
        return (want % self.width, want // self.width) if want >= 0 else None


def run(program, *settings):
    done = subprocess.run([program, *settings], capture_output=True, text=True)
    return Run(done.stdout)


def rings(run):
    """The rings of robots that wait for one another: each wants the tile
    the next stands on. Each a list of robots, from the one of the least
    number on."""
    at = run.at()
    following = {}
    for robot in run.robots.values():
        wanted = run.wanted(robot)
        if wanted and wanted != (robot["x"], robot["y"]) and wanted in at:
            following[robot["n"]] = at[wanted]["n"]
    found, seen = [], {}
    for start in sorted(following):
        path, n = [], start
        while n in following and n not in seen:
            seen[n] = start
            path.append(n)
            n = following[n]
        if n in following and seen[n] == start:
            ring = path[path.index(n):]
            first = ring.index(min(ring))
            found.append([run.robots[k] for k in ring[first:] + ring[:first]])
    return found


def picture(run, robots, margin=1):
    """The floor around `robots`, each of them an arrow to the tile it
    is headed for (`*` where it has none, or has just stepped there),
    any other robot `o`, shelves `#`, a
    free station `S`, a free charger `C`."""
    marked = {r["n"] for r in robots}
    left = max(min(r["x"] for r in robots) - margin, 0)
    right = min(max(r["x"] for r in robots) + margin, run.width - 1)
    top = max(min(r["y"] for r in robots) - margin, 0)
    bottom = min(max(r["y"] for r in robots) + margin, run.rows - 1)
    at = run.at()
    lines = []
    for y in range(top, bottom + 1):
        line = ""
        for x in range(left, right + 1):
            robot = at.get((x, y))
            if robot and robot["n"] in marked:
                wanted = run.wanted(robot)
                step = (wanted[0] - x, wanted[1] - y) if wanted else None
                line += {(1, 0): ">", (-1, 0): "<", (0, 1): "v",
                         (0, -1): "^"}.get(step, "*")
            elif robot:
                line += "o"
            elif x % 3 and 2 <= y <= run.rows - 3:
                line += "#"
            elif y == 0 and x % 6 == 3:
                line += "S"
            elif y == run.rows - 1 and x % 6 == 0 and x > 0:
                line += "C"
            else:
                line += "."
        lines.append(f"  y={y:<4d} {line}")
    return f"  x={left}..{right}\n" + "\n".join(lines)
