#!/bin/sh
# Seeds a second on one, two and four machines: do more machines run more
# halls, and the same ones?
#
#   aws/scale.sh up       starts NODES (4) c7a.4xlarge, n0 to n3, pushes
#                         the sources to each and starts setup there
#   aws/scale.sh ready    says which have done setup
#   aws/scale.sh run      on 1, on 2 and on 4 of them at once, EACH (4000)
#                         seeds a machine, each machine its own stretch
#                         from FIRST (200001) on; writes
#                         build/warehouse/aws/scale.txt, a line a round:
#                         machines, seeds, the seconds of the slowest,
#                         seeds a second (each machine's own, added up)
#   aws/scale.sh down     fetches each one's results (build/warehouse/aws/n0,
#                         ...) and terminates them
#
# 64 vCPUs at once; aws/preflight.sh says what an hour of a c7a.4xlarge
# costs. The seeds are inside the million of the sweep, so
# aws/compare.py n0 <the sweep's file> holds their lines against it.
set -e
here=$(cd "$(dirname "$0")" && pwd)
KEY=${KEY:-ent-warehouse}
NODES=${NODES:-4}
EACH=${EACH:-4000}
FIRST=${FIRST:-200001}
SSH="ssh -i $HOME/.ssh/$KEY.pem -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15"
RUN=Work/ent-lang/examples/warehouse/aws/run.sh
ip() { read -r _ a < "$here/instance-n$1.txt"; echo "$a"; }
last=$((NODES - 1))

case ${1:?up, ready, run or down} in
  up)
    for i in $(seq 0 $last); do
      HOURS=${HOURS:-4} "$here/launch.sh" n$i
    done
    sleep 30
    for i in $(seq 0 $last); do
      "$here/push.sh" n$i > /dev/null
      $SSH ubuntu@"$(ip $i)" '(nohup sh setup.sh > setup.log 2>&1 < /dev/null &)'
    done
    echo "setup started on $NODES machines; aws/scale.sh ready says when it is done"
    ;;
  ready)
    for i in $(seq 0 $last); do
      echo "n$i: $($SSH ubuntu@"$(ip $i)" 'grep -c "^setup done" setup.log; tail -1 setup.log' | tr '\n' ' ')"
    done
    ;;
  run)
    out="$here/../../../build/warehouse/aws"
    mkdir -p "$out"
    round=0
    for k in 1 2 4; do
      [ $k -le $NODES ] || break
      for i in $(seq 0 $((k - 1))); do
        first=$((FIRST + (round * NODES + i) * EACH))
        $SSH ubuntu@"$(ip $i)" "(nohup sh $RUN sweep $first $EACH > scale-$k.log 2>&1 < /dev/null &)"
      done
      # (Until every one of them says it is done.)
      while :; do
        sleep 10
        done=0
        for i in $(seq 0 $((k - 1))); do
          $SSH ubuntu@"$(ip $i)" "grep -q '^run done' scale-$k.log" 2>/dev/null && done=$((done + 1))
        done
        [ $done -lt $k ] || break
      done
      for i in $(seq 0 $((k - 1))); do
        $SSH ubuntu@"$(ip $i)" "grep ' a second' scale-$k.log | tail -1"
      done | awk -v k=$k '{ seeds += $1; if ($4 > slow) slow = $4; rate += $(NF - 2) }
        END { printf "%d machines, %d seeds, %d s, %.1f seeds a second\n", k, seeds, slow, rate }' \
        | tee -a "$out/scale.txt"
      round=$((round + 1))
    done
    ;;
  down)
    for i in $(seq 0 $last); do
      [ -f "$here/instance-n$i.txt" ] || continue
      "$here/teardown.sh" n$i || true
    done
    ;;
  *) echo "up, ready, run or down" >&2; exit 2 ;;
esac
