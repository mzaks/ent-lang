"""Assemble the x86-64 Linux SDK from the README's Pixi build."""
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
PORTABLE = BUILD / "sdk-linux"
SYSROOT = LLVM / "x86_64-conda-linux-gnu/sysroot"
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


def graphics(work, sdk):
    raylib_source()
    # A separate tree avoids reusing objects from a web build.
    src = work / "src"
    archive = work / "ray.tar"
    subprocess.run(["git", "-C", RAY, "archive", "-o", archive, REV,
                    "src", "LICENSE"], check=True)
    subprocess.run(["tar", "xf", archive, "-C", work], check=True)
    subprocess.run(["make", "-C", src, "-j4", f"CC={LLVM}/bin/clang",
                    "CUSTOM_CFLAGS=-fPIC -MD -idirafter /usr/include"], check=True)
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


def compiler(work, sdk):
    prefix = sdk / "toolchain"
    libs = ("libLLVM.so.22.1", "libclang-cpp.so.22.1", "libomp.so",
            "libgcc_s.so.1", "libstdc++.so.6",
            "libxml2.so.16", "libiconv.so.2", "libz.so.1", "libzstd.so.1")
    for lib in libs:
        copy(LLVM / "lib" / lib, prefix / "lib" / lib)
    for name in ("clang", "llvm-nm", "llvm-objcopy"):
        copy(LLVM / "bin" / name, prefix / "bin" / name)
    for name in ("ent-opt", "ent-translate", "ent-lsp"):
        exe = prefix / "bin" / name
        copy(PORTABLE / "bin" / name, exe)
        old = re.search(r'(?:RUNPATH|RPATH).*?\[(.*?)\]', output("readelf", "-d", exe))
        if not old:
            raise RuntimeError(f"Missing build RPATH in {exe}")
        script = work / "relocate.cmake"
        script.write_text('file(RPATH_CHANGE FILE "${exe}" OLD_RPATH "${old}" '
                          'NEW_RPATH "$ORIGIN/../lib")\n')
        subprocess.run(["cmake", f"-Dexe={exe}", f"-Dold={old[1]}", "-P", script], check=True)
    binaries = [*prefix.glob("bin/*"), *prefix.glob("lib/*.so*")]
    subprocess.run(["strip", "--strip-unneeded", *binaries], check=True)
    for path in binaries:
        deps = output("ldd", path)
        # Whatever is neither here nor glibc's a clean system may not have.
        others = [line.strip() for line in deps.splitlines()
                  if str(prefix) not in line and not re.match(
                      r"\s*(linux-vdso|/lib64/ld-linux|lib(c|m|dl|rt|pthread)\.so)", line)]
        if others:
            raise RuntimeError(f"{path} needs {others}")
        versions = re.findall(r"GLIBC_(\d+)\.(\d+)", output("readelf", "-V", path))
        if any((int(a), int(b)) > (2, 28) for a, b in versions):
            raise RuntimeError(f"{path} requires glibc newer than 2.28")
    loader = SYSROOT / "lib64/ld-linux-x86-64.so.2"
    for exe in prefix.glob("bin/*"):
        output(loader, "--library-path", f"{prefix}/lib:{SYSROOT}/lib64", exe, "--help")
    shutil.copytree(LLVM / "share/licenses", sdk / "licenses/runtime")
    # (Arch's and Debian's copies of the same text.)
    gpl = next(path for path in (Path("/usr/share/licenses/spdx/GPL-3.0-only.txt"),
                                 Path("/usr/share/common-licenses/GPL-3")) if path.is_file())
    copy(gpl, sdk / "licenses/runtime/GPL-3.0.txt")
    headers = "lib/clang/22/include"
    shutil.copytree(LLVM / headers, prefix / headers)
    packages = {"clang-22", "llvm-tools-22", "mlir", "libllvm22", "libclang-cpp22.1",
                "llvm-openmp", "libxml2-16", "libiconv", "libzlib", "zstd",
                "libgcc", "libstdcxx"}
    sources = []
    for record in (LLVM / "conda-meta").glob("*.json"):
        data = json.loads(record.read_text())
        if data["name"] in packages:
            info = Path(data["link"]["source"]) / "info"
            notices = sdk / "licenses" / record.stem
            # (GCC's are those in share/licenses, above.)
            if (info / "licenses").is_dir():
                shutil.copytree(info / "licenses", notices)
            elif data["name"] not in ("libgcc", "libstdcxx"):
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
        "symbols. Each one's source is at the address below; the patches and scripts it was built with are in its `recipe`\n"
        "folder here. ent-lang's own source is at https://github.com/mzaks/ent-lang\n"
        f"and raylib's at https://github.com/raysan5/raylib (commit {REV}).\n\n"
        "| Package | Version | License | Source | Binary package |\n|---|---|---|---|---|\n"
        + "\n".join(sorted(sources)) + "\n")


def main():
    if output("uname", "-sm") != "Linux x86_64":
        raise SystemExit("Build on Linux x86_64")
    subprocess.run(["cmake", "-S", ROOT, "-B", PORTABLE, "-G", "Ninja",
                    f"-DCMAKE_MAKE_PROGRAM={LLVM}/bin/ninja",
                    f"-DMLIR_DIR={LLVM}/lib/cmake/mlir", f"-DLLVM_DIR={LLVM}/lib/cmake/llvm",
                    f"-DCMAKE_C_COMPILER={LLVM}/bin/clang", f"-DCMAKE_CXX_COMPILER={LLVM}/bin/clang++",
                    f"-Dzstd_LIBRARY={LLVM}/lib/libzstd.so",
                    f"-DZLIB_LIBRARY_RELEASE={LLVM}/lib/libz.so.1",
                    f"-DLIBXML2_LIBRARY={LLVM}/lib/libxml2.so.16",
                    f"-DENT_LIT={LLVM}/bin/lit", "-DCMAKE_BUILD_TYPE=Release"], check=True)
    subprocess.run(["cmake", "--build", PORTABLE, "-j6", "--target", "ent-opt",
                    "ent-translate", "ent-lsp"], check=True)
    version = output("git", "-C", ROOT, "describe", "--tags", "--always", "--dirty")
    name = f"ent-lang-{version}-linux-x86_64-glibc228"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        sdk = work / name
        compiler(work, sdk)
        graphics(work, sdk)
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


if __name__ == "__main__":
    main()
