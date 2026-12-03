#!/usr/bin/env bash
set -euo pipefail
PHASE1="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$PHASE1/.." && pwd)"
action="${1:-status}";shift || true
task=all
if [[ "$action" == start && $# -gt 0 ]]; then
  case "$1" in all|evaluate|multisource) task="$1";shift ;; esac
fi
export RIND_TMUX_SESSION=rind_active_chain
export RIND_TMUX_OUTPUT_ROOT="$PHASE1/outputs/active_chain_v1"
export RIND_TMUX_RUNNER="$PHASE1/run_active_chain.sh"
export RIND_TMUX_TASK="$task"
export RIND_TMUX_JOB_LABEL=evaluation
export RIND_TMUX_CPP_STACKTRACES=0
export RIND_TMUX_FRONTEND=./Phase1_Single_Source_Single_Intensity/run_active_chain_tmux.sh
exec "$ROOT/run_implicit_slots_tmux.sh" "$action" "$@"
