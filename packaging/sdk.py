"""What the SDKs for Linux (linux.py) and macOS (macos.py) are both made of."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
LLVM = Path(os.environ.get("ENT_TOOLCHAIN") or BUILD / "toolchain/.pixi/envs/default").resolve()
RAY = BUILD / "raylib"
REV = "dbc56a87da87d973a9c5baa4e7438a9d20121d28"


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def copy(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, dest)


def raylib_source():
    """The pinned commit, from a clone in build/raylib if there is one."""
    if not (RAY / ".git").exists():
        subprocess.run(["git", "init", "-q", RAY], check=True)
    if subprocess.run(["git", "-C", RAY, "cat-file", "-e", REV + "^{commit}"],
                      stderr=subprocess.DEVNULL).returncode:
        subprocess.run(["git", "-C", RAY, "fetch", "-q", "--depth", "1",
                        "https://github.com/raysan5/raylib.git", REV], check=True)


def graphics(work, sdk, cc, flags):
    raylib_source()
    # A separate tree avoids reusing objects from a web build.
    src = work / "src"
    archive = work / "ray.tar"
    subprocess.run(["git", "-C", RAY, "archive", "-o", archive, REV,
                    "src", "LICENSE"], check=True)
    subprocess.run(["tar", "xf", archive, "-C", work], check=True)
    subprocess.run(["make", "-C", src, "-j4", f"CC={cc}",
                    f"CUSTOM_CFLAGS=-fPIC -MD {flags}"], check=True)
    for name in ("libraylib.a", "raylib.h", "raymath.h", "rlgl.h"):
        copy(src / name, sdk / "toolchain/raylib" / name)
    copy(work / "LICENSE", sdk / "licenses/raylib.txt")
    copy(src / "external/glfw/LICENSE.md", sdk / "licenses/glfw.md")
    # The single-file libraries that went into it carry their notices in
    # their own text.
    used = {name for made in src.glob("*.d")
            for name in re.findall(r"external/[\w.]+\.[ch]\b", made.read_text())}
    if not {"external/miniaudio.h", "external/stb_image.h"} <= used:
        raise RuntimeError(f"raylib's bundled libraries not found: {used}")
    for name in used:
        copy(src / name, sdk / "licenses/raylib" / Path(name).name)


def notices(sdk, packages, elsewhere=()):
    """The licenses of the conda packages the binaries are from, and where
    their source is. `elsewhere`: those whose license the caller copies."""
    packages = set(packages)
    sources = []
    for record in (LLVM / "conda-meta").glob("*.json"):
        data = json.loads(record.read_text())
        if data["name"] in packages:
            info = Path(data["link"]["source"]) / "info"
            notices = sdk / "licenses" / record.stem
            if (info / "licenses").is_dir():
                shutil.copytree(info / "licenses", notices)
            elif data["name"] not in elsewhere:
                raise RuntimeError(f"No license in {info}")
            recipe = next(path for path in (info / "recipe/rendered_recipe.yaml",
                                            info / "recipe/meta.yaml") if path.is_file())
            origin = re.search(r"https?://\S+\.(?:tar\.\w+|tgz|zip)", recipe.read_text())
            if not origin:
                raise RuntimeError(f"No source address in {recipe}")
            # How it was made, patches and scripts included: what the GPL
            # and LGPL ask for beside the source itself.
            shutil.copytree(info / "recipe", notices / "recipe")
            sources.append(f"| {data['name']} | {data['version']} | {data['license']} "
                           f"| {origin[0]} | {data['url']} |")
            packages.remove(data["name"])
    if packages:
        raise RuntimeError(f"Missing dependency notices for {packages}")
    (sdk / "licenses/SOURCES.md").write_text(
        "# Where the bundled binaries come from\n\n"
        "Packages of conda-forge, changed only by leaving out their debugging\n"
        "symbols. Each one's source is at the address below; the patches and\n"
        "scripts it was built with are in its `recipe` folder here. ent-lang's own\n"
        "source is at https://github.com/mzaks/ent-lang\n"
        f"and raylib's at https://github.com/raysan5/raylib (commit {REV}).\n\n"
        "| Package | Version | License | Source | Binary package |\n|---|---|---|---|---|\n"
        + "\n".join(sorted(sources)) + "\n")


def build(folder, *options):
    """The compiler and the language server, in build/<folder>."""
    subprocess.run(["cmake", "-S", ROOT, "-B", BUILD / folder, "-G", "Ninja",
                    f"-DCMAKE_MAKE_PROGRAM={LLVM}/bin/ninja",
                    f"-DMLIR_DIR={LLVM}/lib/cmake/mlir", f"-DLLVM_DIR={LLVM}/lib/cmake/llvm",
                    f"-DCMAKE_C_COMPILER={LLVM}/bin/clang", f"-DCMAKE_CXX_COMPILER={LLVM}/bin/clang++",
                    f"-DENT_LIT={LLVM}/bin/lit", "-DCMAKE_BUILD_TYPE=Release", *options], check=True)
    subprocess.run(["cmake", "--build", BUILD / folder, "-j6", "--target", "ent-opt",
                    "ent-translate", "ent-lsp"], check=True)


def package(system, compiler, cc, flags):
    """An archive for `system`, tried, in build/dist: with what
    compiler(work, sdk) puts in it and raylib compiled by `cc`."""
    version = output("git", "-C", ROOT, "describe", "--tags", "--always", "--dirty")
    name = f"ent-lang-{version}-{system}"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp).resolve()
        sdk = work / name
        compiler(work, sdk)
        graphics(work, sdk, cc, flags)
        files = output("git", "-C", ROOT, "ls-files", "devices", "lib/*.ent")
        for path in [*files.splitlines(), "LICENSE", "THIRD_PARTY_NOTICES", "tools/ent",
                     "tools/ent_test.c", "tools/ent_debug.c", "tools/ent_debug.h",
                     "tools/ent_dap.py", "tools/ent_dap.h", "tools/ent_docs.py", "tools/ent_api.html.in", "docs/ent-lang.svg",
                     "examples/testing/motion.ent", "examples/testing/motion_test.ent",
                     "examples/testing/reversal_test.ent", "examples/testing/teams_test.ent",
                     "tools/map/ent_map.ent", "examples/hello.ent", "examples/bounce.ent"]:
            copy(ROOT / path, sdk / path)
        subprocess.run(["python3", sdk / "tools/ent", "doc", "--html", sdk / "api.html"],
                       check=True)
        copy(ROOT / "packaging/QUICKSTART.md", sdk / "README.md")
        (sdk / "VERSION").write_text(version + "\n")
        (sdk / "bin").mkdir()
        (sdk / "bin/ent").symlink_to("../tools/ent")
        (sdk / "bin/ent-lsp").symlink_to("../toolchain/bin/ent-lsp")
        archive = work / (name + ".tar.gz")
        subprocess.run(["tar", "-czf", archive, "-C", work, name], check=True)
        checksum = work / (archive.name + ".sha256")
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        checksum.write_text(f"{digest}  {archive.name}\n")
        subprocess.run(["python3", ROOT / "packaging/smoke.py", archive], check=True)
        dist = BUILD / "dist"
        dist.mkdir(exist_ok=True)
        shutil.move(archive, dist / archive.name)
        shutil.move(checksum, dist / checksum.name)
        copy(ROOT / "packaging/install.py", dist / "install.py")
        print(dist / archive.name)

