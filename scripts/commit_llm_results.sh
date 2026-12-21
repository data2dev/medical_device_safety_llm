#!/usr/bin/env bash
# Commit llm_runs/ and results/ from a workflow run back to the branch it ran on.
# Two jobs (API models, Ollama) may push at the same time: they write different cache and
# progress files, and results/RESULTS.md is rebuilt from every metrics.json after the merge.
set -euo pipefail
what="${1:-LLM}"
branch="${GITHUB_REF_NAME:?}"
git config user.name "${GIT_NAME:-Amit}"
git config user.email "${GIT_EMAIL:-221250703+data2dev@users.noreply.github.com}"
git add llm_runs results
if git diff --cached --quiet; then
  echo "nothing new to commit"
  exit 0
fi
git commit -q -m "LLM runs (${what}): cached responses and results, workflow run ${GITHUB_RUN_ID:-local}"
for i in 1 2 3 4 5; do
  git pull -q --rebase -X theirs origin "$branch"
  python -m maude_signal.eval table > /dev/null
  if ! git diff --quiet results/RESULTS.md; then
    git add results/RESULTS.md
    git commit -q --amend --no-edit
  fi
  if git push -q origin "HEAD:$branch"; then
    exit 0
  fi
  sleep $((i * 15))
done
echo "push failed" >&2
exit 1
