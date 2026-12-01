#!/usr/bin/env bash
# Run SmartFeed AI on one small EC2 server with a fixed public address (run once, in CloudShell,
# after infra/bootstrap.sh and the first image push).
#
#   bash infra/deploy_ec2.sh
#
# Creates (all tagged Project=smartfeed):
#   * an instance role that can pull from ECR and be managed by Systems Manager (no SSH keys)
#   * a security group open on 80 (dashboard) and 8000 (API) only
#   * a t3.small (2 GB) Amazon Linux 2023 server, "standard" CPU credits so it can't run up
#     surprise burst charges, encrypted 20 GB disk, IMDSv2 only
#   * an Elastic IP, so the link stays the same across stop/start
# and lets the GitHub role deploy (Systems Manager command) and start/stop the server.
# Safe to re-run: existing resources are reused.
set -euo pipefail

REGION="${AWS_REGION:-eu-north-1}"
NAME=smartfeed-ai
INSTANCE_TYPE="${INSTANCE_TYPE:-t3.small}"
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REGISTRY="${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com"
export AWS_DEFAULT_REGION="$REGION"
TAGS="{Key=Name,Value=${NAME}},{Key=Project,Value=smartfeed}"
step() { printf '\n== %s\n' "$1"; }

step "Instance role smartfeed-ec2"
if ! aws iam get-role --role-name smartfeed-ec2 >/dev/null 2>&1; then
  aws iam create-role --role-name smartfeed-ec2 --description "SmartFeed server: pull images, SSM" \
    --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
  aws iam attach-role-policy --role-name smartfeed-ec2 \
    --policy-arn arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly
  aws iam attach-role-policy --role-name smartfeed-ec2 \
    --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
  aws iam create-instance-profile --instance-profile-name smartfeed-ec2 >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name smartfeed-ec2 --role-name smartfeed-ec2
  echo "created; waiting for IAM to propagate"; sleep 15
else
  echo "exists"
fi

step "Security group smartfeed-web (ports 80 and 8000)"
VPC=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values=smartfeed-web Name=vpc-id,Values="$VPC" \
  --query 'SecurityGroups[0].GroupId' --output text)
if [ "$SG" = "None" ]; then
  SG=$(aws ec2 create-security-group --group-name smartfeed-web --vpc-id "$VPC" \
    --description "SmartFeed dashboard (80) and API (8000)" \
    --tag-specifications "ResourceType=security-group,Tags=[${TAGS}]" --query GroupId --output text)
  for port in 80 8000; do
    aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port "$port" --cidr 0.0.0.0/0 >/dev/null
  done
  echo "created $SG"
else
  echo "exists $SG"
fi

step "Elastic IP"
ALLOC=$(aws ec2 describe-addresses --filters "Name=tag:Name,Values=${NAME}" --query 'Addresses[0].AllocationId' --output text)
if [ "$ALLOC" = "None" ]; then
  ALLOC=$(aws ec2 allocate-address --domain vpc \
    --tag-specifications "ResourceType=elastic-ip,Tags=[${TAGS}]" --query AllocationId --output text)
fi
IP=$(aws ec2 describe-addresses --allocation-ids "$ALLOC" --query 'Addresses[0].PublicIp' --output text)
echo "$IP"

step "Server"
ID=$(aws ec2 describe-instances --filters "Name=tag:Name,Values=${NAME}" \
  Name=instance-state-name,Values=pending,running,stopping,stopped \
  --query 'Reservations[0].Instances[0].InstanceId' --output text)
if [ "$ID" = "None" ]; then
  AMI=$(aws ssm get-parameter --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
    --query Parameter.Value --output text)
  cat > /tmp/user-data.sh <<EOF
#!/bin/bash
set -euxo pipefail
dnf install -y docker
systemctl enable --now docker
fallocate -l 1G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
echo '/swapfile none swap defaults 0 0' >> /etc/fstab
cat > /usr/local/bin/smartfeed-update <<'EOS'
#!/bin/bash
# Pull the latest image and (re)start the API and dashboard containers.
set -euo pipefail
REGION=${REGION}
REGISTRY=${REGISTRY}
PUBLIC_IP=${IP}
IMAGE=\$REGISTRY/smartfeed-ai:latest
LOGS="--log-opt max-size=10m --log-opt max-file=3"
aws ecr get-login-password --region \$REGION | docker login --username AWS --password-stdin \$REGISTRY
docker pull \$IMAGE
docker network inspect smartfeed >/dev/null 2>&1 || docker network create smartfeed
docker rm -f api dashboard 2>/dev/null || true
docker run -d --name api --network smartfeed --restart unless-stopped -p 8000:8000 \$LOGS \$IMAGE
for i in \$(seq 1 60); do curl -sf localhost:8000/health >/dev/null && break; sleep 3; done
docker run -d --name dashboard --network smartfeed --restart unless-stopped -p 80:8501 \$LOGS \\
  -e SMARTFEED_API_URL=http://api:8000 -e SMARTFEED_PUBLIC_API_URL=http://\$PUBLIC_IP:8000 \\
  \$IMAGE streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0
docker image prune -f >/dev/null
curl -sf localhost:8000/health && echo
EOS
chmod +x /usr/local/bin/smartfeed-update
/usr/local/bin/smartfeed-update
EOF
  ID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$INSTANCE_TYPE" \
    --iam-instance-profile Name=smartfeed-ec2 --security-group-ids "$SG" \
    --credit-specification CpuCredits=standard \
    --metadata-options HttpTokens=required,HttpEndpoint=enabled \
    --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=20,VolumeType=gp3,Encrypted=true}' \
    --user-data file:///tmp/user-data.sh \
    --tag-specifications "ResourceType=instance,Tags=[${TAGS}]" "ResourceType=volume,Tags=[${TAGS}]" \
    --query 'Instances[0].InstanceId' --output text)
  echo "launched $ID"
else
  echo "exists $ID"
fi
aws ec2 wait instance-running --instance-ids "$ID"
aws ec2 associate-address --instance-id "$ID" --allocation-id "$ALLOC" >/dev/null
echo "running, address attached"

step "Let GitHub deploy to and start/stop the server"
cat > /tmp/deploy-policy.json <<EOF
{
  "Version": "2012-10-17",
  "Statement": [
    {"Sid": "Describe", "Effect": "Allow", "Action": ["ec2:DescribeInstances", "ec2:DescribeAddresses",
      "ssm:GetCommandInvocation", "ssm:ListCommandInvocations"], "Resource": "*"},
    {"Sid": "StartStop", "Effect": "Allow", "Action": ["ec2:StartInstances", "ec2:StopInstances"],
     "Resource": "arn:aws:ec2:${REGION}:${ACCOUNT}:instance/*",
     "Condition": {"StringEquals": {"aws:ResourceTag/Project": "smartfeed"}}},
    {"Sid": "RunOnServer", "Effect": "Allow", "Action": "ssm:SendCommand",
     "Resource": "arn:aws:ec2:${REGION}:${ACCOUNT}:instance/*",
     "Condition": {"StringEquals": {"aws:ResourceTag/Project": "smartfeed"}}},
    {"Sid": "RunShellScript", "Effect": "Allow", "Action": "ssm:SendCommand",
     "Resource": "arn:aws:ssm:${REGION}::document/AWS-RunShellScript"}
  ]
}
EOF
aws iam put-role-policy --role-name smartfeed-github-actions --policy-name smartfeed-deploy \
  --policy-document file:///tmp/deploy-policy.json && echo "done"

printf '\n== SmartFeed AI will be live in about 5 minutes (first boot pulls the image):\n'
echo "Dashboard: http://${IP}"
echo "API docs:  http://${IP}:8000/docs"
