# Building the SDKs

GitHub builds both, Linux's and the Mac's, and tries them, on a push to the
branch `releases` or of a tag `v*`; a tag makes a draft of a release with
them, to be published by hand ([workflow](../.github/workflows/release.yml)).
A version is its date, `v2026.12.24`, without zeros in front (`v2027.1.5`); a
second one on a day ends in `.2`.
What the two share is in `sdk.py`. For the Mac, on one with Apple's chips:
`brew install llvm@22 pixi`, `pixi install --locked` in `.github/toolchain`,
then `.github/ci.sh sdk`. The rest of this page is on Linux's.

Use the Linux x86-64 Pixi setup in the [build instructions](../docs/building.md)
with LLVM 22.1.8. Keep the Pixi package cache for the license files. The
packager uses Python 3.10+, CMake, Git, GNU make, GCC, binutils, tar, gzip,
FileCheck on PATH, the GPL text at `/usr/share/licenses/spdx/GPL-3.0-only.txt`
and raylib's Linux X11 and OpenGL build dependencies.
It reads a pinned commit from a local raylib clone. From the repository root,
if you don't already have that clone, run

```sh
git clone https://github.com/raysan5/raylib.git build/raylib
```

Then run

```sh
python3 packaging/linux.py
```

This configures a separate Release build in `build/sdk-linux` with Pixi's
Clang and glibc 2.28 sysroot. It builds native raylib in a temporary
directory and creates an installer, tarball and SHA-256 file in `build/dist/` after
testing the extracted archive. The driver resolves its own path through
symlinks. Keep the SDK directory together when moving it.

To rerun the tests on a trusted local archive, pass its path to
`python3 packaging/smoke.py`. The tests use a fresh HOME and restrict PATH
to the public SDK commands and host build tools. They compile Bounce and
check its dependencies without opening a window. Run the
[quickstart](QUICKSTART.md) on a graphical desktop to check rendering.

Packaging checks the glibc symbol versions of the executables and bundled
shared libraries, and starts each executable with the sysroot's 2.28 loader.
The archive includes the GCC runtimes used by the tools. Programs built
with the SDK use the host development environment. Verify installation
on clean target distributions and review bundled dependency notices
before publishing.
