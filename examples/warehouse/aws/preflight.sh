#!/bin/sh
# Before launching: who we are, the region, the on-demand vCPU quotas
# (64 are needed for x86 or arm, 8 of the G quota for gpu), and the
# hourly on-demand Linux price of each instance type. Starts nothing.
REGION=${REGION:-$(aws configure get region)}
echo "== identity"; aws sts get-caller-identity --output text || exit 1
echo "== region $REGION"
echo "== on-demand standard vCPU quota (L-1216C47A)"
aws service-quotas get-service-quota --region "$REGION" --service-code ec2 \
  --quota-code L-1216C47A --query 'Quota.Value' --output text
echo "== on-demand G and VT vCPU quota (L-DB2E81BA)"
aws service-quotas get-service-quota --region "$REGION" --service-code ec2 \
  --quota-code L-DB2E81BA --query 'Quota.Value' --output text
echo "== instances running now"
aws ec2 describe-instances --region "$REGION" --filters Name=instance-state-name,Values=pending,running \
  --query 'Reservations[].Instances[].[InstanceId,InstanceType,LaunchTime]' --output text
for t in c7a.16xlarge c8g.16xlarge c7a.4xlarge g5.2xlarge; do
  price=$(aws pricing get-products --region us-east-1 --service-code AmazonEC2 \
    --filters "Type=TERM_MATCH,Field=instanceType,Value=$t" \
              "Type=TERM_MATCH,Field=regionCode,Value=$REGION" \
              "Type=TERM_MATCH,Field=operatingSystem,Value=Linux" \
              "Type=TERM_MATCH,Field=tenancy,Value=Shared" \
              "Type=TERM_MATCH,Field=preInstalledSw,Value=NA" \
              "Type=TERM_MATCH,Field=capacitystatus,Value=Used" \
    --query 'PriceList[0]' --output text 2>/dev/null |
    python3 -c "import json,sys
t=sys.stdin.read().strip()
d=json.loads(t) if t and t!='None' else None
print(next(iter(next(iter(d['terms']['OnDemand'].values()))['priceDimensions'].values()))['pricePerUnit']['USD'] if d else '?')")
  echo "== $t: \$$price/hour"
done
