"""Test a trusted local SDK archive away from the checkout."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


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
    report = work / "test results.jsonl"
    if "4 passed, 0 failed" not in run("ent", "test", sdk / "examples/testing",
                                      "--report", report):
        raise RuntimeError("SDK native tests failed")
    results = [json.loads(line) for line in report.read_text().splitlines()]
    if len(results) != 4 or not all(case["passed"] and case["literal"] for case in results):
        raise RuntimeError("SDK test report failed")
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
    run("ent", "map", "--no-window", "hello.ent")
    run("ent", "build", "--no-cache", "balls/main.ent", "-o", "bounce")
    deps = subprocess.check_output(["ldd", work / "bounce"], text=True)
    if "raylib" in deps or "not found" in deps:
        raise RuntimeError(deps)
    test = Path(__file__).resolve().parents[1] / "test/Lsp/server.test"
    reply = run("ent-lsp", "-lit-test", input=test.read_text())
    subprocess.run(["FileCheck", test], input=reply, text=True, check=True)
    print("Installer checks, new projects, SDK relocation, Hello, parallel Hello, map, Bounce build and LSP passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        smoke(Path(sys.argv[1]).resolve(), Path(tmp))
