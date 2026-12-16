#!/bin/sh
# Fetches the instance's results and logs into build/warehouse/aws/<kind>/.
set -e
kind=${1:?x86, arm or gpu}
here=$(cd "$(dirname "$0")" && pwd)
KEY=${KEY:-ent-warehouse}
read -r ID IP < "$here/instance-$kind.txt"
out="$here/../../../build/warehouse/aws/$kind"
mkdir -p "$out"
rsync -az -e "ssh -i $HOME/.ssh/$KEY.pem" ubuntu@"$IP":runs/ "$out/" || true
rsync -az -e "ssh -i $HOME/.ssh/$KEY.pem" ubuntu@"$IP":setup.log ubuntu@"$IP":run.log "$out/" || true
echo "results in $out"
