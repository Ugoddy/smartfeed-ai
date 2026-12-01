#!/usr/bin/env bash
# One-time AWS setup for SmartFeed AI (run in AWS CloudShell, or anywhere with admin credentials).
#
#   bash infra/bootstrap.sh you@example.com
#
# Creates, in eu-north-1 (Stockholm; set AWS_REGION to change):
#   * a monthly cost budget that emails you at 80% (actual) and 100% (forecast)
#   * an ECR repository for the Docker image (scan on push, keeps the last 3 images)
#   * a private S3 bucket for the trained model files (they are not in git: MIND licence)
#   * GitHub OIDC sign-in and an IAM role that only this repo's main branch can use, allowed
#     only to push images to that repository and read that bucket. No access keys anywhere.
# Safe to re-run: existing resources are kept.
set -euo pipefail

EMAIL="${1:?usage: bash infra/bootstrap.sh you@example.com}"
REGION="${AWS_REGION:-eu-north-1}"
GITHUB_REPO="${GITHUB_REPO:-Ugoddy/smartfeed-ai}"
BUDGET_USD="${BUDGET_USD:-13}"     # about £10
REPO_NAME=smartfeed-ai
ROLE_NAME=smartfeed-github-actions

ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
BUCKET="smartfeed-ai-models-${ACCOUNT}"
OIDC_ARN="arn:aws:iam::${ACCOUNT}:oidc-provider/token.actions.githubusercontent.com"
echo "Account ${ACCOUNT}, region ${REGION}, repo ${GITHUB_REPO}"

step() { printf '\n== %s\n' "$1"; }

step "Budget: \$${BUDGET_USD}/month"
if aws budgets describe-budget --account-id "$ACCOUNT" --budget-name smartfeed-monthly >/dev/null 2>&1; then
  echo "exists"
else
  aws budgets create-budget --account-id "$ACCOUNT" \
    --budget "{\"BudgetName\":\"smartfeed-monthly\",\"BudgetLimit\":{\"Amount\":\"${BUDGET_USD}\",\"Unit\":\"USD\"},\"TimeUnit\":\"MONTHLY\",\"BudgetType\":\"COST\"}" \
    --notifications-with-subscribers "[
      {\"Notification\":{\"NotificationType\":\"ACTUAL\",\"ComparisonOperator\":\"GREATER_THAN\",\"Threshold\":80,\"ThresholdType\":\"PERCENTAGE\"},
       \"Subscribers\":[{\"SubscriptionType\":\"EMAIL\",\"Address\":\"${EMAIL}\"}]},
      {\"Notification\":{\"NotificationType\":\"FORECASTED\",\"ComparisonOperator\":\"GREATER_THAN\",\"Threshold\":100,\"ThresholdType\":\"PERCENTAGE\"},
       \"Subscribers\":[{\"SubscriptionType\":\"EMAIL\",\"Address\":\"${EMAIL}\"}]}]"
  echo "created"
fi

step "ECR repository ${REPO_NAME}"
if aws ecr describe-repositories --repository-names "$REPO_NAME" --region "$REGION" >/dev/null 2>&1; then
  echo "exists"
else
  aws ecr create-repository --repository-name "$REPO_NAME" --region "$REGION" \
    --image-scanning-configuration scanOnPush=true --query repository.repositoryUri --output text
fi
aws ecr put-lifecycle-policy --repository-name "$REPO_NAME" --region "$REGION" --lifecycle-policy-text \
  '{"rules":[{"rulePriority":1,"description":"keep the last 3 images","selection":{"tagStatus":"any","countType":"imageCountMoreThan","countNumber":3},"action":{"type":"expire"}}]}' \
  >/dev/null && echo "lifecycle: keep last 3 images"

step "S3 bucket ${BUCKET} (private)"
if aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
  echo "exists"
else
  aws s3api create-bucket --bucket "$BUCKET" --region "$REGION" \
    --create-bucket-configuration LocationConstraint="$REGION" >/dev/null && echo "created"
fi
aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
echo "public access blocked"

step "GitHub OIDC provider"
if aws iam get-open-id-connect-provider --open-id-connect-provider-arn "$OIDC_ARN" >/dev/null 2>&1; then
  echo "exists"
else
  aws iam create-open-id-connect-provider --url https://token.actions.githubusercontent.com \
    --client-id-list sts.amazonaws.com >/dev/null && echo "created"
fi

step "IAM role ${ROLE_NAME} (only ${GITHUB_REPO}, main branch)"
# GitHub's OIDC subject can be the classic "repo:owner/name:..." or the immutable form with
# numeric IDs, "repo:owner@<owner_id>/name@<repo_id>:...". Trust both, for main only.
IDS=$(curl -fsSL "https://api.github.com/repos/${GITHUB_REPO}" |
  python3 -c "import json, sys; r = json.load(sys.stdin); print(r['owner']['id'], r['id'])")
read -r OWNER_ID REPO_ID <<< "$IDS"
SUB_CLASSIC="repo:${GITHUB_REPO}:ref:refs/heads/main"
SUB_IMMUTABLE="repo:${GITHUB_REPO%%/*}@${OWNER_ID}/${GITHUB_REPO#*/}@${REPO_ID}:ref:refs/heads/main"
cat > /tmp/trust.json <<EOF
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Principal": {"Federated": "${OIDC_ARN}"},
    "Action": "sts:AssumeRoleWithWebIdentity",
    "Condition": {
      "StringEquals": {
        "token.actions.githubusercontent.com:aud": "sts.amazonaws.com",
        "token.actions.githubusercontent.com:sub": ["${SUB_IMMUTABLE}", "${SUB_CLASSIC}"]
      }
    }
  }]
}
EOF
cat > /tmp/permissions.json <<EOF
{
  "Version": "2012-10-17",
  "Statement": [
    {"Sid": "EcrLogin", "Effect": "Allow", "Action": "ecr:GetAuthorizationToken", "Resource": "*"},
    {"Sid": "EcrPush", "Effect": "Allow",
     "Action": ["ecr:BatchCheckLayerAvailability", "ecr:BatchGetImage", "ecr:CompleteLayerUpload",
                "ecr:DescribeImages", "ecr:GetDownloadUrlForLayer", "ecr:InitiateLayerUpload",
                "ecr:PutImage", "ecr:UploadLayerPart"],
     "Resource": "arn:aws:ecr:${REGION}:${ACCOUNT}:repository/${REPO_NAME}"},
    {"Sid": "ReadModels", "Effect": "Allow", "Action": ["s3:GetObject", "s3:ListBucket"],
     "Resource": ["arn:aws:s3:::${BUCKET}", "arn:aws:s3:::${BUCKET}/*"]}
  ]
}
EOF
if aws iam get-role --role-name "$ROLE_NAME" >/dev/null 2>&1; then
  aws iam update-assume-role-policy --role-name "$ROLE_NAME" --policy-document file:///tmp/trust.json
  echo "exists (trust policy refreshed)"
else
  aws iam create-role --role-name "$ROLE_NAME" --assume-role-policy-document file:///tmp/trust.json \
    --description "GitHub Actions for ${GITHUB_REPO}: push images, read model files" >/dev/null
  echo "created"
fi
aws iam put-role-policy --role-name "$ROLE_NAME" --policy-name smartfeed-ci \
  --policy-document file:///tmp/permissions.json && echo "permissions attached"

ROLE_ARN=$(aws iam get-role --role-name "$ROLE_NAME" --query Role.Arn --output text)
printf '\n== Done. Add these as GitHub repository variables (Settings > Secrets and variables > Actions > Variables):\n'
echo "AWS_REGION=${REGION}"
echo "AWS_ROLE_ARN=${ROLE_ARN}"
echo "MODEL_BUCKET=${BUCKET}"
echo "Then upload the model files to s3://${BUCKET}/models/"
