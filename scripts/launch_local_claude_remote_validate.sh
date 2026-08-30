#!/usr/bin/env bash
set -Eeuo pipefail

# Claude-agent Ralph loop for an autoresearch run.
# Runs the Ralph loop locally with the Claude Code CLI as the search agent,
# validating each candidate on the SHARED multi-host xTB worker pool reachable
# via the coordinator <remote-host> Redis :6385. Because the pool spans
# several hosts, run_remote_experiment.sh must submit xyz paths that resolve on
# every host -> REMOTE_MOLECULES_DIR points at the shared repo molecules dir.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

REMOTE_SSH_HOST="${REMOTE_SSH_HOST:-}"
JUMP_HOST="${JUMP_HOST:-}"
REMOTE_VALIDATE_HOST="${REMOTE_VALIDATE_HOST:-}"
REMOTE_REDIS_HOST="${REMOTE_REDIS_HOST:-}"
REMOTE_REDIS_PORT="${REMOTE_REDIS_PORT:-}"
REMOTE_REPO="${REMOTE_REPO:-}"
REMOTE_MOLECULES_DIR="${REMOTE_MOLECULES_DIR:-}"
REMOTE_STAGE_ROOT="${REMOTE_STAGE_ROOT:-}"
CHECK_REMOTE_RALPH_ACTIVE="${CHECK_REMOTE_RALPH_ACTIVE:-1}"
ALLOW_REMOTE_RALPH_ACTIVE="${ALLOW_REMOTE_RALPH_ACTIVE:-0}"

RALPH_BIN="${RALPH_BIN:-$HOME/.local/bin/ralph}"
CLAUDE_BIN="${CLAUDE_BIN:-$HOME/.local/bin/claude}"
CLAUDE_MODEL="${CLAUDE_MODEL:-claude-opus-5}"
CLAUDE_EFFORT="${CLAUDE_EFFORT:-high}"
RALPH_LAST_ACTIVITY_TIMEOUT="${RALPH_LAST_ACTIVITY_TIMEOUT:-45m}"
BRANCH_NAME="$(git branch --show-current 2>/dev/null || printf detached)"
BRANCH_SLUG="$(printf '%s' "$BRANCH_NAME" | tr -c 'A-Za-z0-9._-' '_')"
SESSION_NAME="${SESSION_NAME:-local-claude-${BRANCH_SLUG}}"
LOG_DIR="${LOG_DIR:-logs_autoresearch}"

remote_cmd() {
  local command="$1"
  if [[ -n "$JUMP_HOST" ]]; then
    ssh -T -o BatchMode=yes -o ConnectTimeout=15 "$JUMP_HOST" \
      "ssh -T -o BatchMode=yes -o ConnectTimeout=15 $REMOTE_SSH_HOST '$command'"
  else
    ssh -T -o BatchMode=yes -o ConnectTimeout=15 "$REMOTE_SSH_HOST" "$command"
  fi
}

if [[ ! -x "$RALPH_BIN" ]]; then
  printf 'Ralph is not executable: %s\n' "$RALPH_BIN" >&2
  exit 1
fi

if [[ ! -x "$CLAUDE_BIN" ]]; then
  printf 'Claude CLI is not executable: %s\n' "$CLAUDE_BIN" >&2
  exit 1
fi

# Shared-pool Redis must be reachable.
remote_cmd "cd $REMOTE_REPO && python - <<'PY'
import redis
print(redis.Redis(host='$REMOTE_REDIS_HOST', port=$REMOTE_REDIS_PORT).ping())
PY" >/dev/null

if [[ "$CHECK_REMOTE_RALPH_ACTIVE" == "1" && "$ALLOW_REMOTE_RALPH_ACTIVE" != "1" ]]; then
  if remote_cmd "ps -eo pid,cmd | grep -E '(ralph|cursor-agent|codex)' | grep '$REMOTE_REPO' | grep -v grep" >/dev/null; then
    printf 'Remote Ralph/Codex/Cursor loop appears active on %s:%s.\n' "$REMOTE_VALIDATE_HOST" "$REMOTE_REPO" >&2
    printf 'Stop the remote loop first, or set ALLOW_REMOTE_RALPH_ACTIVE=1 to share workers intentionally.\n' >&2
    exit 2
  fi
fi

mkdir -p "$LOG_DIR"
log_path="$LOG_DIR/ralph-local-claude-$(date +%Y%m%d-%H%M%S).log"
pid_path="$LOG_DIR/${SESSION_NAME}.pid"
completion_promise="RALPH_AUTORESEARCH_NEVER_COMPLETE_LOCAL_$(date +%Y%m%d_%H%M%S)"

cmd=(
  "$RALPH_BIN"
  --prompt-file ralph_autoresearch_prompt.md
  --prompt-template ralph_autoresearch_template.md
  --agent claude-code
  --model "$CLAUDE_MODEL"
  --max-iterations 0
  --completion-promise "$completion_promise"
  --no-commit
  --no-questions
  --last-activity-timeout "$RALPH_LAST_ACTIVITY_TIMEOUT"
  --
  --effort "$CLAUDE_EFFORT"
)

export PATH="$HOME/.local/bin:$HOME/.bun/bin:$PATH"
export RALPH_CLAUDE_BINARY="$CLAUDE_BIN"
export REMOTE_SSH_HOST
export JUMP_HOST
export REMOTE_VALIDATE_HOST
export REMOTE_REPO
export REMOTE_MOLECULES_DIR
export REMOTE_REDIS_HOST
export REMOTE_REDIS_PORT
export REMOTE_STAGE_ROOT

if [[ "${FOREGROUND:-0}" == "1" ]]; then
  "${cmd[@]}" 2>&1 | tee -a "$log_path"
else
  nohup "${cmd[@]}" >> "$log_path" 2>&1 &
  printf '%s\n' "$!" > "$pid_path"
  printf 'Started local Ralph/Claude loop pid=%s\n' "$(<"$pid_path")"
  printf 'Log: %s\n' "$log_path"
  printf 'Stop: kill $(cat %s)\n' "$pid_path"
fi
