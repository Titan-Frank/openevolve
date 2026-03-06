#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

BUNDLE_FILE="${SCRIPT_DIR}/initial_skill_bundle.yaml"
if [[ $# -gt 0 && "${1}" != -* ]]; then
  BUNDLE_FILE="${1}"
  shift
fi

if [[ "${BUNDLE_FILE}" != /* ]]; then
  BUNDLE_FILE="${SCRIPT_DIR}/${BUNDLE_FILE}"
fi

if [[ ! -f "${BUNDLE_FILE}" ]]; then
  echo "Skill bundle not found: ${BUNDLE_FILE}" >&2
  exit 1
fi

cd "${SCRIPT_DIR}"

python "${ROOT_DIR}/openevolve-run.py" \
  "${BUNDLE_FILE}" \
  "${SCRIPT_DIR}/evaluator.py" \
  --config "${SCRIPT_DIR}/config.yaml" \
  "$@"
