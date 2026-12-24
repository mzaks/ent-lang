"""Assemble the x86-64 Linux SDK from the Pixi build in docs/building.md."""
from pathlib import Path
import re
import shutil
import subprocess

from sdk import BUILD, LLVM, build, copy, notices, output, package

SYSROOT = LLVM / "x86_64-conda-linux-gnu/sysroot"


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
        copy(BUILD / "sdk-linux/bin" / name, exe)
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
    notices(sdk, {"clang-22", "llvm-tools-22", "mlir", "libllvm22", "libclang-cpp22.1",
                  "llvm-openmp", "libxml2-16", "libiconv", "libzlib", "zstd",
                  "libgcc", "libstdcxx"},
            # (Those in share/licenses, above.)
            elsewhere=("libgcc", "libstdcxx"))


def main():
    if output("uname", "-sm") != "Linux x86_64":
        raise SystemExit("Build on Linux x86_64")
    build("sdk-linux", f"-Dzstd_LIBRARY={LLVM}/lib/libzstd.so",
          f"-DZLIB_LIBRARY_RELEASE={LLVM}/lib/libz.so.1",
          f"-DLIBXML2_LIBRARY={LLVM}/lib/libxml2.so.16")
    package("linux-x86_64-glibc228", compiler, f"{LLVM}/bin/clang", "-idirafter /usr/include")


if __name__ == "__main__":
    main()
