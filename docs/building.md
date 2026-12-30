# Building ent-lang from source

To use ent-lang, [install a release](../README.md#install). This page is for
working on the compiler itself. How the packages of a release are made is in
[packaging](../packaging/README.md).

## Build

Requires Homebrew's `llvm@22` (tested with 22.1.8, which ships MLIR, FileCheck
and `mlir-runner`), CMake, and `libomp` where programs are built with `--parallel --threads=openmp` (as some tests are). `lit` lives in a local venv.

```sh
python3 -m venv .venv && .venv/bin/pip install lit
cmake -S . -B build -DMLIR_DIR=/opt/homebrew/opt/llvm@22/lib/cmake/mlir \
      -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j
cmake --build build --target check-ent
build/bin/ent-opt examples/integrate.mlir
```

On Linux any LLVM 22 that ships MLIR and its CMake files will do. Where the
distribution packages none (Arch packages LLVM without MLIR), conda-forge
has it; with [pixi](https://pixi.sh), into the ignored `build/`:

```sh
mkdir -p build/toolchain && cd build/toolchain
pixi init . -c conda-forge
pixi add mlir=22.1.8 llvmdev=22.1.8 clang=22.1.8 clangxx=22.1.8 \
         llvm-openmp=22.1.8 lld=22.1.8 lit ninja
cd ../..
LLVM=$PWD/build/toolchain/.pixi/envs/default
# conda-forge's LLVM leaves out the test tools; the distribution's llvm
# package (same major version) has them.
for t in FileCheck not count split-file; do ln -s /usr/bin/$t $LLVM/bin/; done
cmake -S . -B build -G Ninja -DCMAKE_MAKE_PROGRAM=$LLVM/bin/ninja \
      -DMLIR_DIR=$LLVM/lib/cmake/mlir -DLLVM_DIR=$LLVM/lib/cmake/llvm \
      -DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++ \
      -DENT_LIT=$LLVM/bin/lit -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build
cmake --build build --target check-ent
```

`ent-opt` and `ent-translate` are compiled with the system's clang against
the environment's libraries; the tests and benchmarks compile with the
environment's clang. Tested on Arch Linux, x86-64. Removing `build/`
removes the toolchain with it. In [the compiler's
examples](compiler.md#a-first-run-by-hand), set `LLVM` to that prefix instead of
Homebrew's.

On every push to `main` and every pull request GitHub builds the compiler and
runs the tests on Ubuntu 24.04 ([workflow](../.github/workflows/tests.yml), its
steps in [ci.sh](../.github/ci.sh)). On a Mac it does so once a
week and for releases ([workflow](../.github/workflows/tests-mac.yml)). Tests that need a GPU, Mojo, Goose,
Emscripten, the CL SDK, a keyring or a game's own files are skipped there: run
those here.
