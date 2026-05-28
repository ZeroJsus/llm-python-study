#!/bin/zsh
set -euo pipefail

PROJECT_ROOT="/Users/rongxin/Documents/work/python-project/rag-demo"
PROJECT_CODEX_HOME="$PROJECT_ROOT/.codex-home"
PROJECT_AUTH_FILE="$PROJECT_CODEX_HOME/auth.json"

if [[ ! -f "$PROJECT_AUTH_FILE" ]]; then
  echo "Missing project auth file: $PROJECT_AUTH_FILE" >&2
  exit 1
fi

cd "$PROJECT_ROOT"
exec env -u OPENAI_API_KEY CODEX_HOME="$PROJECT_CODEX_HOME" codex "$@"
