"""Assemble the SDK for Macs with Apple's chips, from .github/toolchain."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from sdk import BUILD, LLVM, build, copy, notices, output, package

# The oldest macOS it runs on, unless a bundled library asks for a newer one.
OLDEST = "13.0"


def needs(binary):
    """The libraries a binary loads, but itself."""
    lines = output("otool", "-L", binary).splitlines()[1:]
    names = [line.strip().split(" (")[0] for line in lines]
    return [name for name in names if Path(name).name != Path(binary).name]


def compiler(work, sdk):
    prefix = sdk / "toolchain"
    for name in ("clang", "llvm-nm", "llvm-objcopy"):
        copy(LLVM / "bin" / name, prefix / "bin" / name)
    for name in ("ent-opt", "ent-translate", "ent-lsp"):
        copy(BUILD / "sdk-macos/bin" / name, prefix / "bin" / name)
    # Every library these load that macOS has not, and those load in turn.
    copy(LLVM / "lib/libomp.dylib", prefix / "lib/libomp.dylib")
    waiting = [*prefix.glob("bin/*"), prefix / "lib/libomp.dylib"]
    taken = {"libomp.dylib"}
    while waiting:
        for name in needs(waiting.pop()):
            library = Path(name).name
            if name.startswith(("/usr/lib/", "/System/")) or library in taken:
                continue
            if not name.startswith("@rpath/") and not name.startswith(str(LLVM)):
                raise RuntimeError(f"Unexpected library {name}")
            copy(LLVM / "lib" / library, prefix / "lib" / library)
            taken.add(library)
            waiting.append(prefix / "lib" / library)
    for path in [*prefix.glob("bin/*"), *prefix.glob("lib/*.dylib")]:
        path.chmod(0o755)
        subprocess.run(["strip", "-x", path], check=True, stderr=subprocess.DEVNULL)
        commands = output("otool", "-l", path)
        for old in set(re.findall(r"cmd LC_RPATH\n.*\n\s+path (.*) \(offset", commands)):
            subprocess.run(["install_name_tool", "-delete_rpath", old, path], check=True,
                           stderr=subprocess.DEVNULL)
        here = "@loader_path/../lib" if path.parent.name == "bin" else "@loader_path"
        change = ["-add_rpath", here]
        if path.parent.name == "lib":
            change += ["-id", f"@rpath/{path.name}"]
        for name in needs(path):
            if name.startswith(str(LLVM)):
                change += ["-change", name, f"@rpath/{Path(name).name}"]
        subprocess.run(["install_name_tool", *change, path], check=True,
                       stderr=subprocess.DEVNULL)
        # (Apple's chips run nothing unsigned: signed anew as it was changed,
        # by nobody in particular.)
        subprocess.run(["codesign", "--force", "--sign", "-", path], check=True,
                       stderr=subprocess.DEVNULL)
        if str(LLVM) in output("otool", "-l", path):
            raise RuntimeError(f"{path} still names {LLVM}")
        oldest = re.search(r"minos (\d+)\.(\d+)", commands)
        if oldest and (int(oldest[1]), int(oldest[2])) > tuple(map(int, OLDEST.split("."))):
            raise RuntimeError(f"{path} requires macOS {oldest[1]}.{oldest[2]}")
    for exe in prefix.glob("bin/*"):
        # (Without the environment: what it loads is what it carries.)
        subprocess.run([exe, "--help"], check=True, stdout=subprocess.DEVNULL, env={})
    headers = "lib/clang/22/include"
    shutil.copytree(LLVM / headers, prefix / headers)
    # Whose they are: each library's package, by its list of files.
    packages = {"clang-22", "llvm-tools-22", "mlir"}
    for record in (LLVM / "conda-meta").glob("*.json"):
        data = json.loads(record.read_text())
        if taken & {os.path.basename(name) for name in data["files"] if name.startswith("lib/")}:
            packages.add(data["name"])
    notices(sdk, packages)


def main():
    if output("uname", "-sm") != "Darwin arm64":
        raise SystemExit("Build on a Mac with one of Apple's chips")
    os.environ["SDKROOT"] = output("xcrun", "--show-sdk-path")
    os.environ["MACOSX_DEPLOYMENT_TARGET"] = OLDEST
    build("sdk-macos", f"-DCMAKE_OSX_DEPLOYMENT_TARGET={OLDEST}", f"-DCMAKE_PREFIX_PATH={LLVM}")
    package("macos-arm64", compiler, "cc", "")


if __name__ == "__main__":
    main()
