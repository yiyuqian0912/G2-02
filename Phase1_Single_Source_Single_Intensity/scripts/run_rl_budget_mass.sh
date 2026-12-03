#!/usr/bin/env bash
set -euo pipefail
host=${RIND_SSH_HOST:-}
port=${RIND_SSH_PORT:-22}
need_ssh() { [[ -n "$host" ]] || { echo "Set RIND_SSH_HOST (user@server) and RIND_SSH_PORT." >&2; exit 1; }; }
server_root=/home/qq/yiyu/RIND_Phase2_Training_Minimal
phase=Phase1_Single_Source_Single_Intensity
run_rel=outputs/active_rl/single_source_rl_frontier16_minimum_full
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
package="$here/output/rl_budget_eval/RIND_Phase2_Update.tar.gz"
session=rind_rl_budget_mass
remote_eval="/home/qq/yiyu/rl_budget_eval"
case "${1:-help}" in
  upload)
    need_ssh
    ssh -p "$port" "$host" "mkdir -p '$remote_eval'"
    scp -P "$port" "$package" "$host:$remote_eval/RIND_Phase2_Update.tar.gz"
    ssh -p "$port" "$host" "tar -xzf '$remote_eval/RIND_Phase2_Update.tar.gz' -C '$remote_eval'"
    ;;
  fetch|collect)
    need_ssh
    dest="${RIND_LOCAL_RESULTS:-$here/../results/rl_budget_mass_v1}"
    mkdir -p "$dest"
    results="$server_root/$phase/$run_rel/budget_mass_v1"
    if [[ "$1" == collect ]]; then
      # Keep one authenticated SSH connection while waiting, then transfer both files.
      ssh -o ServerAliveInterval=30 -p "$port" "$host" \
        "while tmux has-session -t '=$session' 2>/dev/null; do sleep 30; done; test -s '$results/rl_budget_results.sha256' || { tail -n 15 '$results/run.log' >&2; exit 1; }"
    fi
    from="$host:$results"
    scp -P "$port" "$from/rl_budget_results.sha256" "$from/rl_budget_results.tar.gz" "$dest/"
    (cd "$dest" && shasum -a 256 -c rl_budget_results.sha256 && tar -xzf rl_budget_results.tar.gz)
    echo "$dest/index.html"
    ;;
  start|run)
    action=$1; shift
    exp="${RIND_RL_RUN:-$server_root/$phase/$run_rel}"
    out="${RIND_RL_OUTPUT:-$exp/budget_mass_v1}"
    mkdir -p "$out"
    if [[ "$action" == start ]]; then
      if tmux has-session -t "=$session" 2>/dev/null; then
        echo "Session already running: $session"; exit 0
      fi
      printf -v worker_cmd '%q ' bash "$here/scripts/run_rl_budget_mass.sh" run "$@"
      tmux new-session -d -s "$session" "$worker_cmd"
      echo "tmux attach -t $session"
      echo "Log: $out/run.log"
    else
      python="${RIND_PYTHON:-}"
      if [[ -z "$python" ]]; then
        for candidate in "$server_root/$phase/.venv/bin/python" "$server_root/.venv/bin/python" "$here/.venv/bin/python"; do
          if [[ -x "$candidate" ]]; then python=$candidate; break; fi
        done
      fi
      [[ -n "$python" && -x "$python" ]] || { echo "Set RIND_PYTHON to the project's Python executable." >&2; exit 1; }
      export PYTHONPATH="$here/src:$here/vendor/rind-dataset${PYTHONPATH:+:$PYTHONPATH}"
      export MPLBACKEND=Agg
      "$python" -u "$here/scripts/rl_budget_mass.py" --run "$exp" --output "$out" "$@" 2>&1 | tee -a "$out/run.log"
    fi
    ;;
  status)
    exp="${RIND_RL_RUN:-$server_root/$phase/$run_rel}"
    out="${RIND_RL_OUTPUT:-$exp/budget_mass_v1}"
    if tmux has-session -t "=$session" 2>/dev/null; then echo RUNNING
    elif [[ -s "$out/rl_budget_results.sha256" ]]; then echo COMPLETE
    else echo "No active session or completed result bundle"; fi
    if [[ -f "$out/run.log" ]]; then tail -n 12 "$out/run.log"; fi
    ;;
  *) echo "Mac: upload | fetch | collect (wait then fetch). Server: start | run | status";;
esac
