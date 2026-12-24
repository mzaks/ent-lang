"""Test a trusted local SDK archive away from the checkout."""
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import xml.etree.ElementTree as xml


def smoke(archive, work):
    prefix = work / "installed sdk"
    sdk = prefix / "share/ent-lang/current"
    host = work / "host"
    host.mkdir()
    for name in ("python3", "cc", "c++", "ld", "as"):
        (host / name).symlink_to(shutil.which(name))
    env = {"HOME": str(work), "PATH": f"{prefix}/bin:{host}"}

    def run(*cmd, **kwargs):
        return subprocess.check_output(cmd, cwd=work, env=env, text=True,
                                       timeout=120, **kwargs)

    install = ["python3", Path(__file__).with_name("install.py").resolve(),
               archive, "--prefix", prefix]
    def reject(*cmd):
        if subprocess.run(cmd, cwd=work, env=env, stderr=subprocess.PIPE).returncode == 0:
            raise RuntimeError(f"Unexpected success: {cmd}")

    bad = work / "bad.tar.gz"
    bad.write_bytes(b"damaged")
    (work / "bad.tar.gz.sha256").write_text("0" * 64)
    reject(*install[:2], bad, *install[3:])
    # Nor may an archive write outside its folder, by a name or a link.
    for entries in ([("../out", None)], [("/out", None)], [("sdk/up", "../../..")],
                    [("sdk/a", "b"), ("sdk/a/out", None)]):
        with tarfile.open(bad, "w:gz") as bundle:
            for name, target in entries:
                entry = tarfile.TarInfo(name)
                if target:
                    entry.type, entry.linkname = tarfile.SYMTYPE, target
                bundle.addfile(entry, io.BytesIO())
        (work / "bad.tar.gz.sha256").write_text(hashlib.sha256(bad.read_bytes()).hexdigest())
        result = subprocess.run([*install[:2], bad, *install[3:]], cwd=work, env=env,
                                text=True, capture_output=True, timeout=120)
        if result.returncode == 0 or "Unexpected entry" not in result.stderr:
            raise RuntimeError(f"Unsafe archive accepted: {entries} {result.stderr}")
    conflict = work / "other/bin/ent"
    conflict.parent.mkdir(parents=True)
    conflict.write_text("existing command")
    reject(*install[:-1], work / "other")
    if conflict.read_text() != "existing command":
        raise RuntimeError("Installer overwrote a conflicting command")
    run(*install)
    run(*install)
    print(run("ent", "version").strip())
    if "component Print" not in run("ent", "doc", "console::Print"):
        raise RuntimeError("SDK symbol lookup failed")
    run("ent", "doc", "--html", work / "reference.html")
    if (work / "reference.html").read_bytes() != (sdk / "api.html").read_bytes():
        raise RuntimeError("SDK reference differs from installed sources")
    junit = work / "junit.xml"
    coverage = work / "coverage.json"
    report = work / "test results.jsonl"
    if "6 passed, 0 failed" not in run("ent", "test", sdk / "examples/testing",
                                      "--coverage-report", coverage, "--report", report,
                                      "--min-coverage", "100", "--report-junit", junit):
        raise RuntimeError("SDK native tests failed")
    step = run("ent", "test", "--step", "--filter", "two half steps",
               sdk / "examples/testing/motion_test.ent",
               input="s\ns\nprint dt\ncurrent\nn\nentity 0\nc\n", stderr=subprocess.STDOUT)
    if not all(value in step for value in ("dt  f32  0.5", "motion.Position x=2", "motion.Position x=5")):
        raise RuntimeError(f"SDK test debugger failed\n{step}")
    lines = json.loads(coverage.read_text())
    if xml.parse(junit).getroot().get("tests") != "6":
        raise RuntimeError("SDK JUnit report failed")
    if not lines["branches_total"] or not lines["covered"] or lines["covered"] > lines["total"]:
        raise RuntimeError("SDK coverage report failed")
    results = [json.loads(line) for line in report.read_text().splitlines()]
    if len(results) != 6 or not all(case["passed"] and case["literal"] for case in results):
        raise RuntimeError("SDK test report failed")
    mutations = work / "mutations.jsonl"
    if "1 killed, 0 survived" not in run("ent", "mutate", "--limit", "1", "--report", mutations,
                                         sdk / "examples/testing/motion_test.ent"):
        raise RuntimeError("SDK mutation testing failed")
    if json.loads(mutations.read_text().splitlines()[-1])["counts"]["KILLED"] != 1:
        raise RuntimeError("SDK mutation report failed")
    failing = work / "counterexample.ent"
    failing.write_text('property "threshold" { given { let n = any(i32, 0, 100) } '
                       'when {} then { assert n < 7 } }')
    first = subprocess.run(["ent", "test", "--remember", "--seed", "18446744073709551615", "--case", "2", failing],
                           cwd=work, env=env, text=True, capture_output=True, timeout=120)
    if first.returncode != 1 or "n = 7" not in first.stdout or "n = 100" not in first.stdout:
        raise RuntimeError(f"SDK shrinking failed: {first.stdout} {first.stderr}")
    replay = subprocess.run(["ent", "test", "--replay", "--exact", "threshold", failing],
                            cwd=work, env=env, text=True, capture_output=True, timeout=120)
    if replay.returncode != 1 or replay.stdout != first.stdout:
        raise RuntimeError(f"SDK replay failed: {replay.stdout} {replay.stderr}")
    run("ent", "new", "starter")
    reject("ent", "new", "starter")
    run("ent", "fmt", "--check", "starter/main.ent")
    run("ent", "check", "starter/main.ent")
    result = subprocess.check_output(["ent", "run"], cwd=work / "starter", env=env, text=True)
    if "hello from frame 5" not in result:
        raise RuntimeError(result)
    subprocess.run(["ent", "build", "-o", "demo"], cwd=work / "starter", env=env, check=True)
    if "hello from frame 5" not in run(work / "starter/demo"):
        raise RuntimeError("Default project build failed")
    run("ent", "new", "balls", "--template", "bounce")
    run("ent", "fmt", "balls/main.ent")
    run("ent", "fmt", "--check", "balls/main.ent")
    run("ent", "check", "balls/main.ent")
    shutil.copy(sdk / "examples/hello.ent", work)
    for flags in ([], ["--parallel", "--threads=ent"]):
        lines = run("ent", "run", "--no-cache", *flags, "hello.ent").splitlines()
        if [s for s in lines if s.startswith("hello")] != [
                f"hello from frame {i}" for i in range(1, 6)]:
            raise RuntimeError(lines)
    debug = run("ent", "run", "--break", "14", "hello.ent", input="locals\nn\nworld\nq\n",
                stderr=subprocess.STDOUT)
    if ("clock.Time.frame = 1" not in debug or "hello from frame 1" not in debug or "hello from frame 2" in debug
            or "Hit breakpoint 1" not in debug or "late  bool" not in debug):
        raise RuntimeError(f"SDK program debugger failed\n{debug}")
    dap = Path(__file__).resolve().parents[1] / "test/Integration/Inputs/dap_tests.py"
    run("python3", dap, prefix / "bin/ent")
    run("ent", "map", "--no-window", "hello.ent")
    run("ent", "build", "--no-cache", "balls/main.ent", "-o", "bounce")
    loads = ["otool", "-L"] if sys.platform == "darwin" else ["ldd"]
    deps = subprocess.check_output([*loads, work / "bounce"], text=True)
    if "raylib" in deps or "not found" in deps:
        raise RuntimeError(deps)
    test = Path(__file__).resolve().parents[1] / "test/Lsp/server.test"
    reply = run("ent-lsp", "-lit-test", input=test.read_text())
    subprocess.run(["FileCheck", test], input=reply, text=True, check=True)
    print("Installer checks, new projects, SDK relocation, Hello, parallel Hello, map, Bounce build and LSP passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        smoke(Path(sys.argv[1]).resolve(), Path(tmp))
