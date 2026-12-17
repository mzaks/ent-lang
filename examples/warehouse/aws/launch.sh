#!/bin/sh
# Starts one EC2 instance for the warehouse's runs, from this machine.
#
#   aws/launch.sh x86     c7a.16xlarge  (AMD EPYC, 64 cores)
#   aws/launch.sh arm     c8g.16xlarge  (Graviton4, 64 cores: another instruction set)
#   aws/launch.sh gpu     g5.2xlarge    (NVIDIA A10G: the GPU's digest)
#   TYPE=... aws/launch.sh x86          another instance type
#
# Needs the aws CLI signed in and a region set. KEY names the key pair
# (default "ent-warehouse"; made here, the private key in ~/.ssh/$KEY.pem,
# if the region has none of that name). SSH is opened to this machine's
# address alone. The instance shuts itself down after HOURS (10) and is
# then terminated, so a forgotten one costs at most that. Writes the
# instance's id and address to aws/instance-<kind>.txt; aws/teardown.sh
# terminates it.
#
# COSTS MONEY: see aws/preflight.sh for the prices of the day.
set -e
kind=${1:?x86, arm or gpu}
REGION=${REGION:-$(aws configure get region)}
KEY=${KEY:-ent-warehouse}
HOURS=${HOURS:-10}
DISK=${DISK:-80}
case $kind in
  x86) TYPE=${TYPE:-c7a.16xlarge}; ARCH=amd64 ;;
  arm) TYPE=${TYPE:-c8g.16xlarge}; ARCH=arm64 ;;
  # (AWS's Deep Learning Base AMI: Ubuntu 24.04 with NVIDIA's driver and
  # CUDA in /usr/local/cuda, which --gpu needs.)
  gpu) TYPE=${TYPE:-g5.2xlarge}; ARCH=amd64
       AMI=${AMI:-$(aws ssm get-parameter --region "$REGION" --query Parameter.Value --output text \
         --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id)} ;;
  # (One of several small ones, for aws/scale.sh: n0, n1, ...)
  n[0-9]*) TYPE=${TYPE:-c7a.4xlarge}; ARCH=amd64 ;;
  *) echo "x86, arm, gpu or n0, n1, ..." >&2; exit 2 ;;
esac
AMI=${AMI:-$(aws ssm get-parameter --region "$REGION" --query Parameter.Value --output text \
  --name /aws/service/canonical/ubuntu/server/24.04/stable/current/$ARCH/hvm/ebs-gp3/ami-id)}

if ! aws ec2 describe-key-pairs --region "$REGION" --key-names "$KEY" >/dev/null 2>&1; then
  aws ec2 create-key-pair --region "$REGION" --key-name "$KEY" \
    --query KeyMaterial --output text > ~/.ssh/$KEY.pem
  chmod 600 ~/.ssh/$KEY.pem
fi
GROUP=${GROUP:-ent-warehouse-ssh}
SG=$(aws ec2 describe-security-groups --region "$REGION" --group-names "$GROUP" \
  --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null || true)
if [ -z "$SG" ] || [ "$SG" = None ]; then
  SG=$(aws ec2 create-security-group --region "$REGION" --group-name "$GROUP" \
    --description "SSH for the warehouse runs" --query GroupId --output text)
fi
ME=$(curl -fsS https://checkip.amazonaws.com)
aws ec2 authorize-security-group-ingress --region "$REGION" --group-id "$SG" \
  --protocol tcp --port 22 --cidr "$ME/32" >/dev/null 2>&1 || true

data=$(mktemp)
printf '#!/bin/sh\nshutdown -h +%s\n' $((HOURS * 60)) > "$data"
ID=$(aws ec2 run-instances --region "$REGION" --image-id "$AMI" --instance-type "$TYPE" \
  --key-name "$KEY" --security-group-ids "$SG" ${SUBNET:+--subnet-id "$SUBNET"} \
  --instance-initiated-shutdown-behavior terminate \
  --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=$DISK,VolumeType=gp3,DeleteOnTermination=true}" \
  --user-data "file://$data" \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=ent-warehouse-$kind}]" \
  --query 'Instances[0].InstanceId' --output text)
rm -f "$data"
echo "instance $ID ($TYPE), waiting for it to run"
aws ec2 wait instance-running --region "$REGION" --instance-ids "$ID"
IP=$(aws ec2 describe-instances --region "$REGION" --instance-ids "$ID" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
echo "$ID $IP" > "$(dirname "$0")/instance-$kind.txt"
echo "ssh -i ~/.ssh/$KEY.pem ubuntu@$IP   (stops itself in $HOURS hours)"
