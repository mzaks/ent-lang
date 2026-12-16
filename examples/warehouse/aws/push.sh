#!/bin/sh
# Copies what the instance needs, from this machine: the sources at
# COMMIT (a git bundle of main; where nothing is said, main's last), the
# toolchain's pixi.toml and pixi.lock, and setup.sh.
set -e
kind=${1:?x86, arm or gpu}
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
COMMIT=${COMMIT:-$(git -C "$root" rev-parse --short main)}
KEY=${KEY:-ent-warehouse}
read -r ID IP < "$here/instance-$kind.txt"
SSH="ssh -i $HOME/.ssh/$KEY.pem -o StrictHostKeyChecking=accept-new"
tmp=$(mktemp -d)
git -C "$root" bundle create "$tmp/ent.bundle" main
cp "$root/build/toolchain/pixi.toml" "$root/build/toolchain/pixi.lock" "$here/setup.sh" "$tmp/"
echo "$COMMIT" > "$tmp/commit.txt"
scp -i ~/.ssh/$KEY.pem -o StrictHostKeyChecking=accept-new "$tmp"/* ubuntu@"$IP":
rm -rf "$tmp"
echo "pushed $COMMIT; now:"
echo "$SSH ubuntu@$IP '(nohup sh -c \"sh setup.sh > setup.log 2>&1 && sh Work/ent-lang/examples/warehouse/aws/run.sh digests > run.log 2>&1\" > /dev/null 2>&1 < /dev/null &)'"
