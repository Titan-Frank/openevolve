#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# Argument handling:
# - If first arg is an option (starts with -), use default prompt pack.
# - Otherwise treat first arg as prompt pack path.
PROMPT_FILE="${SCRIPT_DIR}/initial_prompt_pack.json"
if [[ $# -gt 0 && "${1}" != -* ]]; then
  PROMPT_FILE="${1}"
  shift
fi

if [[ "${PROMPT_FILE}" != /* ]]; then
  PROMPT_FILE="${SCRIPT_DIR}/${PROMPT_FILE}"
fi

if [[ ! -f "${PROMPT_FILE}" ]]; then
  echo "Prompt pack not found: ${PROMPT_FILE}" >&2
  exit 1
fi

EXTRA_ARGS=("$@")

cd "${SCRIPT_DIR}"

python "${ROOT_DIR}/openevolve-run.py" \
  "${PROMPT_FILE}" \
  "${SCRIPT_DIR}/evaluator.py" \
  --config "${SCRIPT_DIR}/config.yaml" \
  "${EXTRA_ARGS[@]}"
