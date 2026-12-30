"""Drive the native test inspector through its terminal protocol."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

driver = Path(sys.argv[1]).absolute()
os.environ["ENT_BIN"] = str(Path(shutil.which(sys.argv[2])).parent)
os.environ["LLVM_PREFIX"] = str(Path(shutil.which(sys.argv[3])).parents[1])


def run(*args, commands="", status=0, command="test"):
    result = subprocess.run([sys.executable, driver, command, *args],
                            input=commands, text=True, timeout=90,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert result.returncode == status, result.stdout
    return result.stdout


with tempfile.TemporaryDirectory(prefix="ent debug ") as work:
    os.chdir(work)
    motion = ("--filter", "two half steps",
              driver.parent.parent / "examples/testing/motion_test.ent")
    assert "serial test run" in run("--parallel", "--debug", *motion, status=2)
    assert "ent> " not in run("--debug", *motion)
    steps = run("--step", *motion, commands="world\nentities Position\nn\nentity #0\nn\nn\nentity 0\nn\nn\nc\n")
    for event in ("Before run", "After run", "Passed check"):
        assert steps.count(event) == 2, steps
    positions = [steps.index(f"motion.Position x={x}") for x in (2, 5, 8)]
    assert positions == sorted(positions) and "for_count" not in steps, steps

    into = run("--step-into", *motion, commands="s\nn\ns\ns\nwhere\nn\ns\ns\ns\nc\n")
    assert "let ball = spawn" in into and "motion_test.ent:9:3" in into, into
    assert into.count("motion.ent:8:5") == 3 and "distance(v.dx, dt)" in into, into

    bindings = run("--step-into", *motion,
                   commands="s\nprint ball\nn\nlocals\ncurrent\ns\ns\nlocals\ncurrent\nprint p\nprint missing\nn\nprint p\nc\n")
    for detail in ("ball  entity  #0", "dt  f32  0.5", "No current entity.",
                   "p  #0  motion.Position x=2",
                   "v  #0  motion.Velocity dx=6"):
        assert detail in bindings, bindings
    assert bindings.count("No such local binding.") == 2, bindings

    hits = run("--break", "motion.ent:8", *motion,
               commands="current\nc\nprint p\ndelete 1\nbreakpoints\nc\n")
    assert hits.count("Hit breakpoint 1") == 2 and "Before run" not in hits, hits
    assert "motion.Position x=2" in hits and "motion.Position x=5" in hits, hits
    assert "No breakpoints." in hits and "1 passed" in hits, hits

    args = Path("args_test.ent")
    args.write_text("""import text
proc example(msg: text, increment: i32) -> i32 {
  let total = increment + 1
  total
}
test "params" {
  let value = example("hello", 3)
  assert value == 4
}
""")
    scope = run("--step-into", args, commands="locals\ns\nlocals\nn\nlocals\nc\n")
    assert scope.count('msg  text  "hello"') == scope.count("increment  i32  3") == 2, scope
    assert scope.count("total  i32  4") == scope.count("value  i32  4") == 1, scope

    state = Path("state_test.ent")
    state.write_text("""component Player { points: i32 } capacity 4
system gain() {
  for p: mut Player {
    p.points += 2
    p.points += 3
  }
}
test "gain" {
  given {
    let e = spawn { Player { points: 1 } }
  }
  when { run gain() }
  then {
    assert let points = Player(e).points
    assert points == 6
  }
}
""")
    trace = run("--step", "--coverage", state,
                commands="s\ns\nentity 0\ns\nentity 0\nn\nentity 0\nc\n")
    assert trace.count("Statement  ") == 3, trace
    for value in (1, 3, 6):
        assert f"Player points={value}" in trace, trace

    query = Path("query_test.ent")
    query.write_text("""component Player { points: i32 } capacity 4
test "query" {
  let a = spawn { Player { points: 2 } }
  let b = spawn { Player { points: 3 } }
  let title = "hello"
  var score = -6
  score += 1
  for e, p: Player {
    let win = p.points == 2
    assert win
  }
}
""")
    failure = run("--debug", query, commands="locals\ncurrent\nprint\nc\n", status=1)
    for detail in ("a  entity  #0", "b  entity  #1", "e  entity  #1",
                   "score  i32  -5", 'title  text[5]  "hello"', "win  bool  false",
                   "Usage: print NAME", "0 passed, 1 failed"):
        assert detail in failure, failure
    assert failure.count("#1  Player points=3") == 2, failure

    suite = Path("players_test.ent")
    suite.write_text("""component Player { points: i32, ready: bool } capacity 32
tag Active capacity 32
unique Score: i32
test "failure" {
  Score = 29
""" + "".join(f"  let p{i} = spawn {{ Player {{ points: {i}, ready: true }}, Active }}\n"
              for i in range(21)) + """  assert Score == 30
}
test "another failure" {
  assert false
}
""")
    failed = run("--debug", suite, status=1,
                 commands="world\nentities Active\nmore\nentity -1\nentity 10000\nq\n")
    for detail in ("Failed check", "actual: 29", "expected: 30", "Score = 29",
                   "Live entities: 21", "Type more", "#20  Player points=20 ready=true",
                   "Usage: entity ID", "No matching live entity.", "0 passed, 2 failed"):
        assert detail in failed, failed
    assert failed.count("Failed check") == 1, failed
    normal = run(suite, status=1)
    assert "ent> " not in normal and "0 passed, 2 failed" in normal, normal


    program = Path("loop example.ent")
    program.write_text("""component Player { points: i32 } capacity 4
system start() {
  let e = spawn { Player { points: 2 } }
}
proc more(n: i32) -> i32 {
  n + 4
}
system add_points() {
  for p: mut Player {
    let extra = more(p.points)
    p.points += extra
  }
}
schedule setup() { start() }
schedule frame() { add_points() }
main {
  setup()
  loop { frame() }
}
""")
    loop = run("--debug", program, command="run",
               commands="n\nentity 0\nn\ns\ns\ncurrent\ns\nlocals\ns\nlocals\nn\nentity 0\nlocals\nn\nq\n")
    assert loop.count("Before schedule") == 3 and loop.count("After schedule") == 2, loop
    for detail in ("loop example.ent:18:10", "Player points=2", "n  i32  2",
                   "extra  i32  6", "Player points=8", "No visible locals."):
        assert detail in loop, loop
    assert "serial native" in run("--debug", "--parallel", program, command="run", status=2)
    cursor = run("--break", "17", "--break", "loop example.ent:10", program, command="run",
                 commands="breakpoints\nc\nb 10\ndelete 2\ns\nlocals\nn\nentity 0\nq\n")
    assert cursor.count("Hit breakpoint 1") == cursor.count("Hit breakpoint 2") == 1, cursor
    assert "Breakpoint 3" not in cursor and "n  i32  2" in cursor, cursor
    assert "Player points=8" in cursor and "After schedule" in cursor, cursor
    interactive = run("--debug", program, command="run",
                      commands="b\nb -1\nb 1\nb missing.ent:8\nb loop example.ent:10\nc\n"
                               "current\nclear\ndelete 1\nbreakpoints\nn\nq\n")
    assert interactive.count("Usage: break") == 2, interactive
    assert interactive.count("No executable location") == 2, interactive
    for detail in ("Hit breakpoint 1", "Player points=2", "No such breakpoint.", "No breakpoints."):
        assert detail in interactive, interactive
    program.write_text("system idle() {}\n")
    assert "requires a program with a 'main' block" in run("--debug", program, command="run", status=1)

    # A program that stops itself (an assert of a system, no room for another
    # row) pauses once more where that is, and ends as it would have.
    boxes = Path("boxes.ent")
    boxes.write_text("""component Box { n: i32, load: i32, room: i32 } capacity 8
system fill(more: i32) {
  for b: mut Box where b.n == 2 { b.load += more }
}
system room_enough() {
  for b: Box { assert b.load <= b.room }
}
system make() {
  for i in 1..4 { spawn { Box { n: i, load: 0, room: 3 } } }
}
""")
    broken = Path("broken.ent")
    broken.write_text("""import boxes
schedule setup() { make() }
schedule turn() { fill(2) room_enough() }
main { setup() loop { turn() } }
""")
    for last in ("c", "q"):
        stopped = run("--debug", broken, command="run", status=3,
                      commands=f"c\nwhere\nlocals\ncurrent\nentities Box\n{last}\n")
        assert stopped.count("Failed check") == 1, stopped
        assert stopped.count("boxes.ent:6:16") == 3, stopped  # why, where, `where`
        assert stopped.count("n=2 load=4 room=3") == 3, stopped
        assert "does not hold: assert b.load <= b.room" in stopped, stopped
    assert "Failed check" not in run(broken, command="run", status=3)
    full = Path("full.ent")
    full.write_text("""import boxes
schedule setup() { make() }
main { loop { setup() } }
""")
    room = run("--debug", full, command="run", commands="c\nprint i\nc\n", status=3)
    assert "no room for another entity" in room and "boxes.ent:9:" in room, room
    assert "i  i32  3" in room, room
    ruled = Path("boxes_test.ent")
    ruled.write_text("""import boxes
test "boxes" {
  when { run make run fill(4) run room_enough }
  then { assert true }
}
""")
    stopped = run("--debug", ruled, commands="locals\nc\n", status=1)
    assert stopped.count("Failed check") == 1 and "boxes.ent:6:16  boxes" in stopped, stopped
    assert "n=2 load=4 room=3" in stopped and "0 passed, 1 failed" in stopped, stopped

    hello = driver.parent.parent / "examples/hello.ent"
    invalid = run("--break", "12", hello, status=2, command="run")
    assert "No executable location" in invalid and "hello from frame" not in invalid, invalid
    again = run("--break", "28", hello, command="run", commands="c\nclear\nc\n")
    assert again.count("Hit breakpoint 1") == 2 and again.count("hello from frame") == 5, again
    assert again.index("hello from frame 1") < again.rindex("Hit breakpoint 1"), again
    for args, commands, stops in [((), "", 0), (("--debug",), "s\nwhere\nc\n", 1), ((), "", 0)]:
        output = run(*args, hello, command="run", commands=commands)
        assert output.count("hello from frame") == 5, output
        assert output.count("Before schedule") == stops, output
        if stops:
            assert "clock.ent:" in output and "After schedule" not in output, output
