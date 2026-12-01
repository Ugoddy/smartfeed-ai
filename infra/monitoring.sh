#!/usr/bin/env bash
# Alarms for the SmartFeed server (run once, in CloudShell, after infra/deploy_ec2.sh).
#
#   bash infra/monitoring.sh you@example.com
#
# Creates an SNS topic that emails you (confirm the subscription email AWS sends), and:
#   * smartfeed-system-check   AWS hardware/network problem -> auto-recover the server + email
#   * smartfeed-instance-check server unresponsive (OS-level) -> auto-reboot + email
#   * smartfeed-cpu-credits    CPU credit balance low (the server will slow down) -> email
# A stopped server sends no data; missing data never alarms. Safe to re-run.
set -euo pipefail

EMAIL="${1:?usage: bash infra/monitoring.sh you@example.com}"
REGION="${AWS_REGION:-eu-north-1}"
export AWS_DEFAULT_REGION="$REGION"
ID=$(aws ec2 describe-instances --filters Name=tag:Name,Values=smartfeed-ai \
  Name=instance-state-name,Values=pending,running,stopping,stopped \
  --query 'Reservations[0].Instances[0].InstanceId' --output text)
[ "$ID" != "None" ] || { echo "No SmartFeed server: run infra/deploy_ec2.sh first"; exit 1; }

TOPIC=$(aws sns create-topic --name smartfeed-alerts \
  --tags Key=Project,Value=smartfeed --query TopicArn --output text)
if ! aws sns list-subscriptions-by-topic --topic-arn "$TOPIC" \
     --query "Subscriptions[?Endpoint=='${EMAIL}']" --output text | grep -q .; then
  aws sns subscribe --topic-arn "$TOPIC" --protocol email --notification-endpoint "$EMAIL" >/dev/null
  echo "Check ${EMAIL} and click 'Confirm subscription' in the email from AWS Notifications."
fi

alarm() {  # name, description, metric, statistic, threshold, comparison, periods, actions...
  local name=$1 desc=$2 metric=$3 stat=$4 threshold=$5 cmp=$6 periods=$7; shift 7
  aws cloudwatch put-metric-alarm --alarm-name "$name" --alarm-description "$desc" \
    --namespace AWS/EC2 --metric-name "$metric" --dimensions Name=InstanceId,Value="$ID" \
    --statistic "$stat" --period 300 --evaluation-periods "$periods" --threshold "$threshold" \
    --comparison-operator "$cmp" --treat-missing-data notBreaching \
    --alarm-actions "$@" --ok-actions "$TOPIC" --tags Key=Project,Value=smartfeed
  echo "alarm $name"
}
alarm smartfeed-system-check "AWS-side failure: recovering the SmartFeed server" \
  StatusCheckFailed_System Maximum 1 GreaterThanOrEqualToThreshold 2 \
  "arn:aws:automate:${REGION}:ec2:recover" "$TOPIC"
alarm smartfeed-instance-check "SmartFeed server unresponsive: rebooting it" \
  StatusCheckFailed_Instance Maximum 1 GreaterThanOrEqualToThreshold 3 \
  "arn:aws:automate:${REGION}:ec2:reboot" "$TOPIC"
alarm smartfeed-cpu-credits "SmartFeed server is low on CPU credits and will slow down" \
  CPUCreditBalance Minimum 20 LessThanThreshold 3 "$TOPIC"
echo "Done: alarms email ${EMAIL} via ${TOPIC}"
