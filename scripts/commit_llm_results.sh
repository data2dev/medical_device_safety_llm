#!/usr/bin/env bash
# Commit llm_runs/ and results/ from a workflow run back to the branch it ran on.
set -euo pipefail
what="${1:-LLM}"
git config user.name "${GIT_NAME:-Amit}"
git config user.email "${GIT_EMAIL:-221250703+data2dev@users.noreply.github.com}"
git add llm_runs results
if git diff --cached --quiet; then
  echo "nothing new to commit"
  exit 0
fi
git commit -m "LLM runs (${what}): cached responses and results, workflow run ${GITHUB_RUN_ID:-local}"
branch="${GITHUB_REF_NAME:?}"
for i in 1 2 3 4; do
  if git pull --rebase -X theirs origin "$branch" && git push origin "HEAD:$branch"; then
    exit 0
  fi
  sleep $((i * 15))
done
echo "push failed" >&2
exit 1
