#!/bin/sh
# On the instance, after setup.sh; results in ~/runs, which aws/fetch.sh
# brings home.
#
#   run.sh digests            what must be the same as on any machine:
#                             100,000 robots for 1,000 frames of seed 1 on
#                             one thread, on all (--parallel) and, where
#                             there is one, on the GPU; and seeds 1 to 3,000
#                             of the sweep (aws/laptop.txt is this
#                             machine's)
#   run.sh sweep FIRST COUNT  so many seeds from FIRST on, a line each in
#                             ~/runs/seeds-FIRST-COUNT.txt; started again,
#                             it goes on where it was
#   run.sh policies ARGS      aws/policies.py with ARGS (seeds under the
#                             policies, from Python on the library), its
#                             lines in ~/runs/policies.txt
#
# The sweep is 1,000 robots for 20,000 frames with rings of up to 44
# (SETTINGS for another), on as many workers as the machine has threads
# (WORKERS).
set -ex
E=~/Work/ent-lang
W=$E/examples/warehouse
export LLVM_PREFIX=$E/build/toolchain/.pixi/envs/default
if [ -d /usr/local/cuda ]; then export CUDA_PATH=/usr/local/cuda; fi
export ENT_CFLAGS=-march=native
mkdir -p ~/runs ~/bin
SETTINGS=${SETTINGS:-robots=1000 frames=20000 ring=44}
WORKERS=${WORKERS:-$(nproc)}
[ -x ~/bin/one ] || $E/tools/ent build $W/warehouse.ent -o ~/bin/one
case ${1:?digests, sweep or policies} in
  digests)
    [ -x ~/bin/all ] || $E/tools/ent build --parallel $W/warehouse.ent -o ~/bin/all
    : > ~/runs/big.txt
    for which in one all; do
      start=$(date +%s.%N)
      d=$(~/bin/$which robots=100000 frames=1000 seed=1 say=0 | grep '^digest')
      echo "$which $d $(echo "$(date +%s.%N) - $start" | bc) s" >> ~/runs/big.txt
    done
    if [ -d /usr/local/cuda ]; then
      [ -x ~/bin/gpu ] || $E/tools/ent build --gpu $W/warehouse.ent -o ~/bin/gpu
      start=$(date +%s.%N)
      d=$(~/bin/gpu robots=100000 frames=1000 seed=1 say=0 | grep '^digest')
      echo "gpu $d $(echo "$(date +%s.%N) - $start" | bc) s" >> ~/runs/big.txt
    fi
    cat ~/runs/big.txt
    python3 $W/check/sweep.py ~/bin/one 1 3000 $SETTINGS workers=$WORKERS \
      out=$HOME/runs/seeds-1-3000.txt | tail -3 | tee ~/runs/seeds-1-3000.log
    ;;
  sweep)
    first=${2:?the first seed}; count=${3:?how many}
    python3 $W/check/sweep.py ~/bin/one $first $count $SETTINGS workers=$WORKERS \
      out=$HOME/runs/seeds-$first-$count.txt | tee -a ~/runs/seeds-$first-$count.log
    ;;
  policies)
    shift
    export ENT_HALL_LIBRARY=$HOME/bin/libhall.so
    [ -f $ENT_HALL_LIBRARY ] || $E/tools/ent build --shared $W/env.ent -o $ENT_HALL_LIBRARY
    python3 $W/aws/policies.py out=$HOME/runs/policies.txt workers=$WORKERS "$@" \
      | tee -a ~/runs/policies.log
    ;;
esac
echo "run done"
