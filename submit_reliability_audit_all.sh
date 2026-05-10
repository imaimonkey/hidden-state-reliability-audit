#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export AUDIT_ACTION="${AUDIT_ACTION:-all}"
exec bash "$ROOT_DIR/scripts/run_reliability_audit.sh" "$@"
