#!/usr/bin/env bash
set -Eeuo pipefail

DESCRIPTION="${1:-manual}"
PROGRAM="${PROGRAM:-algo.py}"
VALIDATOR="${VALIDATOR:-validate.py}"
RUN_LOG="${RUN_LOG:-run.log}"
SPLIT="${SPLIT:-train}"
MOLECULE_FILES=(
  baseline_XTB.json
  baseline_XTB_rowansci.json
  train_XTB.json
  valid_XTB.json
)

REMOTE_SSH_HOST="${REMOTE_SSH_HOST:-}"
JUMP_HOST="${JUMP_HOST:-}"
REMOTE_VALIDATE_HOST="${REMOTE_VALIDATE_HOST:-}"
REMOTE_REPO="${REMOTE_REPO:-}"
REMOTE_CONDA_SH="${REMOTE_CONDA_SH:-}"
REMOTE_CONDA_ENV="${REMOTE_CONDA_ENV:-autogeomopt}"
REMOTE_PYTHON="${REMOTE_PYTHON:-}"
REMOTE_REDIS_HOST="${REMOTE_REDIS_HOST:-localhost}"
REMOTE_REDIS_PORT="${REMOTE_REDIS_PORT:-6379}"
REMOTE_STAGE_ROOT="${REMOTE_STAGE_ROOT:-}"
# For a multi-host worker pool the submitted xyz paths must resolve on every
# worker host. Set REMOTE_MOLECULES_DIR to a path that exists identically on all
# hosts (e.g. the shared repo's molecules dir) to skip per-run molecule staging.
REMOTE_MOLECULES_DIR="${REMOTE_MOLECULES_DIR:-}"

VALIDATE_TIMEOUT="${VALIDATE_TIMEOUT:-10m}"
KILL_AFTER="${KILL_AFTER:-30s}"

if [[ ! -f "$PROGRAM" ]]; then
  printf 'Program file does not exist: %s\n' "$PROGRAM" >&2
  exit 1
fi

if [[ ! -f "$VALIDATOR" ]]; then
  printf 'Validator file does not exist: %s\n' "$VALIDATOR" >&2
  exit 1
fi

for molecule_file in "${MOLECULE_FILES[@]}"; do
  if [[ ! -f "molecules/$molecule_file" ]]; then
    printf 'Molecule metadata file does not exist: molecules/%s\n' "$molecule_file" >&2
    exit 1
  fi
done

shell_quote() {
  local value="$1"
  printf "'%s'" "${value//\'/\'\\\'\'}"
}

bash_quote() {
  printf '%q' "$1"
}

remote_cmd() {
  local command="$1"
  if [[ -n "$JUMP_HOST" ]]; then
    ssh -T -o BatchMode=yes -o ConnectTimeout=15 "$JUMP_HOST" \
      "ssh -T -o BatchMode=yes -o ConnectTimeout=15 $REMOTE_SSH_HOST $(shell_quote "$command")"
  else
    ssh -T -o BatchMode=yes -o ConnectTimeout=15 "$REMOTE_SSH_HOST" "$command"
  fi
}

branch="$(git branch --show-current 2>/dev/null || printf detached)"
branch_safe="$(printf '%s' "$branch" | tr -c 'A-Za-z0-9._-' '_')"
commit="$(git rev-parse --short HEAD 2>/dev/null || printf unknown)"
timestamp="$(date -u "+%Y-%m-%dT%H:%M:%SZ")"

remote_run_dir="$REMOTE_STAGE_ROOT/$branch_safe"
remote_program="$remote_run_dir/algo.py"
remote_validator="$remote_run_dir/validate.py"
if [[ -n "$REMOTE_MOLECULES_DIR" ]]; then
  remote_molecules_dir="$REMOTE_MOLECULES_DIR"
else
  remote_molecules_dir="$remote_run_dir/molecules"
fi
remote_run_log="$remote_run_dir/last_run.log"

remote_cmd "mkdir -p $(bash_quote "$remote_run_dir") && cat > $(bash_quote "$remote_program")" < "$PROGRAM"
remote_cmd "mkdir -p $(bash_quote "$remote_run_dir") && cat > $(bash_quote "$remote_validator")" < "$VALIDATOR"
if [[ -z "$REMOTE_MOLECULES_DIR" ]]; then
  remote_cmd "mkdir -p $(bash_quote "$remote_molecules_dir")"
  tar -C molecules -cf - "${MOLECULE_FILES[@]}" | remote_cmd \
    "tar -C $(bash_quote "$remote_molecules_dir") -xf - && ln -sfn $(bash_quote "$REMOTE_REPO/molecules/xyz") $(bash_quote "$remote_molecules_dir/xyz")"
fi

{
  printf '== Remote Experiment ==\n'
  printf 'timestamp: %s\n' "$timestamp"
  printf 'description:\n%s\n' "$DESCRIPTION"
  printf 'program: %s\n' "$PROGRAM"
  printf 'validator: %s\n' "$VALIDATOR"
  printf 'split: %s\n' "$SPLIT"
  printf 'local_commit: %s\n' "$commit"
  printf 'local_branch: %s\n' "$branch"
  if [[ -n "$JUMP_HOST" ]]; then
    printf 'remote_host: %s (%s via %s)\n' "$REMOTE_VALIDATE_HOST" "$REMOTE_SSH_HOST" "$JUMP_HOST"
  else
    printf 'remote_host: %s (%s)\n' "$REMOTE_VALIDATE_HOST" "$REMOTE_SSH_HOST"
  fi
  printf 'remote_repo: %s\n' "$REMOTE_REPO"
  printf 'remote_program: %s\n' "$remote_program"
  printf 'remote_validator: %s\n' "$remote_validator"
  printf 'remote_molecules_dir: %s\n' "$remote_molecules_dir"
  printf 'remote_redis: %s:%s\n' "$REMOTE_REDIS_HOST" "$REMOTE_REDIS_PORT"
  printf 'timeout: %s kill_after=%s\n' "$VALIDATE_TIMEOUT" "$KILL_AFTER"
  printf '== Validation Output ==\n'
} >> "$RUN_LOG"

validate_command=$(
  printf '%s; ' 'set -Eeuo pipefail'
  printf 'cd %s; ' "$(bash_quote "$REMOTE_REPO")"
  printf 'source %s; ' "$(bash_quote "$REMOTE_CONDA_SH")"
  printf 'conda activate %s; ' "$(bash_quote "$REMOTE_CONDA_ENV")"
  printf 'rm -f %s; ' "$(bash_quote "$remote_run_log")"
  printf 'PYTHONPATH=%s timeout --kill-after=%s %s %s %s ' \
    "$(bash_quote "$REMOTE_REPO")" \
    "$(bash_quote "$KILL_AFTER")" \
    "$(bash_quote "$VALIDATE_TIMEOUT")" \
    "$(bash_quote "$REMOTE_PYTHON")" \
    "$(bash_quote "$remote_validator")"
  printf -- '--program %s --molecules-dir %s --split %s --redis-host %s --redis-port %s --run-log %s' \
    "$(bash_quote "$remote_program")" \
    "$(bash_quote "$remote_molecules_dir")" \
    "$(bash_quote "$SPLIT")" \
    "$(bash_quote "$REMOTE_REDIS_HOST")" \
    "$(bash_quote "$REMOTE_REDIS_PORT")" \
    "$(bash_quote "$remote_run_log")"
)

set +e
remote_cmd "$validate_command"
status=$?
set -e

remote_cmd "test -f $(bash_quote "$remote_run_log") && cat $(bash_quote "$remote_run_log") || true" >> "$RUN_LOG"
printf '\n' >> "$RUN_LOG"

exit "$status"
