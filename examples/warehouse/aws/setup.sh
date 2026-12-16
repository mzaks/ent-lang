#!/bin/sh
# On the instance (Ubuntu 24.04, x86-64 or arm64), after aws/push.sh:
# the system's packages, LLVM 22 from conda-forge (this repository's pixi
# environment, the same versions), the compiler at the pushed commit,
# and the warehouse's tests. Unattended.
set -ex
cd ~
COMMIT=$(cat commit.txt)
ARCH=$(uname -m)
{ date -u; uname -a; lscpu; free -g; nproc; nvidia-smi || true; } > machine.txt 2>&1

# (The regional EC2 mirror stalled apt once: the main archive.)
sudo sed -i -E 's#https?://[a-z0-9-]+\.ec2\.(archive|ports)\.ubuntu\.com#http://\1.ubuntu.com#g; s#http://archive\.ubuntu\.com/ubuntu-ports#http://ports.ubuntu.com/ubuntu-ports#g' \
  /etc/apt/sources.list.d/*.sources /etc/apt/sources.list 2>/dev/null || true
sudo apt-get update -q
sudo DEBIAN_FRONTEND=noninteractive apt-get install -yq build-essential git rsync \
  python3 python3-numpy curl wget gnupg lsb-release software-properties-common \
  zlib1g-dev libzstd-dev bc
# The test tools (FileCheck, not, count, split-file): LLVM 22 from apt.llvm.org.
wget -q https://apt.llvm.org/llvm.sh
sudo bash llvm.sh 22
sudo DEBIAN_FRONTEND=noninteractive apt-get install -yq llvm-22-tools

mkdir -p Work runs
[ -d Work/ent-lang ] || git clone -q ent.bundle Work/ent-lang
cd Work/ent-lang
git checkout -q "$COMMIT"

# LLVM 22 with MLIR, clang and cmake from conda-forge.
curl -fsSL https://pixi.sh/install.sh | sh
export PATH=$HOME/.pixi/bin:$PATH
mkdir -p build/toolchain
cp ~/pixi.toml ~/pixi.lock build/toolchain/
if [ "$ARCH" = aarch64 ]; then
  (cd build/toolchain && { pixi workspace platform add linux-aarch64 ||
                           pixi project platform add linux-aarch64; })
fi
(cd build/toolchain && pixi add cmake && pixi install)
LLVM=$PWD/build/toolchain/.pixi/envs/default
for t in FileCheck not count split-file; do
  ln -sf /usr/lib/llvm-22/bin/$t $LLVM/bin/$t
done
$LLVM/bin/cmake -S . -B build -G Ninja -DCMAKE_MAKE_PROGRAM=$LLVM/bin/ninja \
  -DMLIR_DIR=$LLVM/lib/cmake/mlir -DLLVM_DIR=$LLVM/lib/cmake/llvm \
  -DCMAKE_C_COMPILER=$LLVM/bin/clang -DCMAKE_CXX_COMPILER=$LLVM/bin/clang++ \
  -DZLIB_LIBRARY=$LLVM/lib/libz.so.1 \
  -DENT_LIT=$LLVM/bin/lit -DCMAKE_BUILD_TYPE=RelWithDebInfo
$LLVM/bin/cmake --build build
if [ -d /usr/local/cuda ]; then export CUDA_PATH=/usr/local/cuda; fi
# The warehouse's tests: what fails here is said, not fatal.
(cd build/test && $LLVM/bin/lit -sv . --filter "warehouse|world_save" > ~/runs/tests.log 2>&1) || true
tail -8 ~/runs/tests.log
cp ~/machine.txt ~/runs/
echo "setup done"
