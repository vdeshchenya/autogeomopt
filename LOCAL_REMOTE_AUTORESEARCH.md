# Launching Autoresearch With Remote Validation

The loop is split: the LLM agent (driven by Ralph) runs **locally in this
checkout**, while every candidate is scored on a **remote** xTB worker pool. The
agent edits only `algo.py`; each cycle it stages that file to the validation host
and runs `validate.py` there, so all candidates in a run are scored on identical
hardware and the numbers stay comparable.

Two launchers, differing only in which agent CLI they drive:

| Launcher | Agent |
|---|---|
| `scripts/launch_local_codex_remote_validate.sh` | Codex |
| `scripts/launch_local_claude_remote_validate.sh` | Claude Code |

Both read the protocol from `program.md` and use `ralph_autoresearch_prompt.md`
as the Ralph prompt, with `ralph_autoresearch_template.md` as the template (which
deliberately hides Ralph's completion sentinel so the loop does not self-stop).

## Prerequisites

- A **validation host** reachable over SSH with: this branch checked out, the
  Linux environment installed from `conda-lock.yml`, a running Redis, and a
  babysat xTB worker pool.
  Bring the pool up there with the `scripts/babysit_validate.sh` command from the
  README's Local evaluation section, against that host's local Redis.
- The Ralph CLI plus your agent CLI installed locally (`RALPH_BIN`, `CODEX_BIN` /
  `CLAUDE_BIN` if they are not on the default paths).
- **The remote checkout must be on the same commit as this one.** The workers
  import `xtb_molecular_system.py`, `utils.py`, and `convergence.py` from the
  remote checkout. A worker running older code will not read the `charge=` line
  from the XYZ files and will silently score every charged molecule on the wrong
  potential.

## Run

From a fresh research branch in this checkout:

```bash
git switch -c exp/autoresearch
rm -f results.tsv
scripts/launch_local_codex_remote_validate.sh
```

The launcher preflights the remote Redis, **refuses to start if another
Ralph/Codex/Claude loop is already running against the same remote checkout**
(this is what stops two loops from silently sharing a worker pool and
interleaving results), then starts Ralph. It prints a log path and writes a PID
file under `logs_autoresearch/`.

Stop the loop with the printed `kill $(cat logs_autoresearch/<session>.pid)`, or
run it attached:

```bash
FOREGROUND=1 scripts/launch_local_codex_remote_validate.sh
```

To share a pool with an already-running loop on purpose:

```bash
ALLOW_REMOTE_RALPH_ACTIVE=1 scripts/launch_local_codex_remote_validate.sh
```

To score a single candidate by hand, without starting a loop:

```bash
scripts/run_remote_experiment.sh "manual validation"
SPLIT=valid scripts/run_remote_experiment.sh "cycle 12 valid-gate"
```

## Overrides

No hostnames are baked in; the defaults in each launcher are only what the last
run used. Override per environment:

| Variable | Purpose |
|---|---|
| `REMOTE_SSH_HOST` | SSH alias used to reach the validation host |
| `JUMP_HOST` | optional SSH jump host in front of `REMOTE_SSH_HOST` |
| `REMOTE_VALIDATE_HOST` | display name of the validation host, used in status messages |
| `REMOTE_REPO` | evaluator checkout on the validation host |
| `REMOTE_STAGE_ROOT` | where the branch-local `algo.py` and baseline metadata are staged |
| `REMOTE_MOLECULES_DIR` | molecules dir the workers resolve XYZ paths against — set this when the pool spans several hosts, so the path is valid on all of them |
| `REMOTE_REDIS_HOST` / `REMOTE_REDIS_PORT` | Redis the workers are attached to |
| `CODEX_MODEL` | model passed through Ralph to Codex |
| `RALPH_BIN`, `CODEX_BIN`, `CLAUDE_BIN` | agent binary paths |
| `ALLOW_REMOTE_RALPH_ACTIVE=1` | start even when a loop is already using that pool |
| `FOREGROUND=1` | run attached instead of detaching |

## Splits

`validate.py --split` selects the benchmark. The loop uses `train` per cycle and
`valid` for the generalization gate (`SPLIT=valid`).
