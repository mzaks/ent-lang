#!/usr/bin/env bash
# What the workflow `tests` runs (workflows/tests.yml), a step a word:
#
#   .github/ci.sh packages      what the tests need, from Ubuntu (24.04) or
#                               Homebrew
#   .github/ci.sh build         ent-opt, ent-translate and ent-lsp
#   .github/ci.sh test 2 4      the second quarter of the tests
#   .github/ci.sh sdk           this system's SDK, tried, in build/dist
#
# LLVM comes from .github/toolchain (`pixi install --locked` there), on a Mac
# from Homebrew, before `build` too. The same steps run in a container of
# ubuntu:24.04, to try a change to them.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$(uname)" = Darwin ]; then
  LLVM=/opt/homebrew/opt/llvm@22
  LIT=$PWD/build/venv/bin/lit
  # (bindgen's, for the devices in Rust.)
  export LIBCLANG_PATH=$LLVM/lib
else
  LLVM=$PWD/.github/toolchain/.pixi/envs/default
  LIT=$LLVM/bin/lit
fi
# The raylib the SDK is packaged with (packaging/sdk.py).
RAYLIB=$(sed -n 's/^REV = "\(.*\)"/\1/p' packaging/sdk.py)

packages() {
  if [ "$(uname)" = Darwin ]; then
    brew install -q llvm@22 libomp raylib
    python3 -m venv build/venv
    build/venv/bin/pip install -q lit==23.1.2 psutil numpy
    return
  fi
  sudo apt-get update -q
  # (llvm-18-tools: FileCheck and its like, which conda-forge leaves out.
  # libclang: bindgen's, for the devices in Rust; GitHub's machines have cargo.)
  sudo apt-get install -qy --no-install-recommends \
    build-essential git llvm-18-tools libclang-18-dev \
    libcurl4-openssl-dev libsqlite3-dev libssl-dev libxml2-dev \
    libopenmpi-dev openmpi-bin \
    libgl1-mesa-dev libx11-dev libxcursor-dev libxi-dev libxinerama-dev \
    libxrandr-dev
  local tool
  for tool in FileCheck not count split-file; do
    ln -sf /usr/lib/llvm-18/bin/$tool "$LLVM/bin/$tool"
  done
  # Ubuntu packages no raylib.
  local source
  source=$(mktemp -d)
  git -C "$source" init -q
  git -C "$source" fetch -q --depth 1 https://github.com/raysan5/raylib.git "$RAYLIB"
  git -C "$source" checkout -q FETCH_HEAD
  make -s -C "$source/src" -j"$(nproc)" RAYLIB_LIBTYPE=SHARED
  sudo make -s -C "$source/src" install RAYLIB_LIBTYPE=SHARED
  sudo ldconfig
  rm -rf "$source"
}

configure() {
  if [ "$(uname)" = Darwin ]; then
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH=/opt/homebrew -DENT_LIT="$LIT" \
      -DMLIR_DIR="$LLVM/lib/cmake/mlir" -DLLVM_DIR="$LLVM/lib/cmake/llvm"
    return
  fi
  # The environment's own compiler: LLVM's libraries want a newer libstdc++
  # than Ubuntu's.
  "$LLVM/bin/cmake" -S . -B build -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$LLVM/bin/ninja" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$LLVM/bin/clang" \
    -DCMAKE_CXX_COMPILER="$LLVM/bin/clang++" \
    -DCMAKE_PREFIX_PATH="$LLVM" -DENT_LIT="$LLVM/bin/lit" \
    -DMLIR_DIR="$LLVM/lib/cmake/mlir" -DLLVM_DIR="$LLVM/lib/cmake/llvm"
}

build() {
  configure
  local cmake=cmake
  [ "$(uname)" = Darwin ] || cmake=$LLVM/bin/cmake
  "$cmake" --build build --target ent-opt ent-translate ent-lsp
}

# (Each run configures: the tests' settings name this machine's paths. The
# programs themselves are the ones `build` left in build/bin.)
run_tests() {
  [ -f build/test/lit.site.cfg.py ] || configure
  "$LIT" -v --order=lexical --run-shard="$1" --num-shards="$2" \
    --time-tests --timeout=2400 --xunit-xml-output="build/tests-$1.xml" build/test
}

# (After the machine's own on the PATH: cmake and FileCheck.)
sdk() {
  local toolchain=$PWD/.github/toolchain/.pixi/envs/default system=linux
  # (FileCheck, on a Mac, from Homebrew's LLVM.)
  [ "$(uname)" = Linux ] || system=macos
  ENT_TOOLCHAIN=$toolchain PATH="$PATH:$toolchain/bin:$LLVM/bin" \
    python3 packaging/$system.py
}

case "${1-}" in
  packages) packages ;;
  build) build ;;
  test) run_tests "${2-1}" "${3-1}" ;;
  sdk) sdk ;;
  *) sed -n '2,13s/^# \{0,1\}//p' "$0"; exit 2 ;;
esac
