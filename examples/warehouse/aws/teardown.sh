#!/bin/sh
# Terminates the instance aws/launch.sh started, after fetching its
# results once more (FETCH=0: without).
set -e
kind=${1:?x86, arm or gpu}
here=$(cd "$(dirname "$0")" && pwd)
REGION=${REGION:-$(aws configure get region)}
read -r ID IP < "$here/instance-$kind.txt"
if [ "${FETCH:-1}" = 1 ]; then
  "$here/fetch.sh" "$kind" || { echo "fetching failed; terminating anyway in 10 s"; sleep 10; }
fi
aws ec2 terminate-instances --region "$REGION" --instance-ids "$ID" --output text
rm "$here/instance-$kind.txt"
