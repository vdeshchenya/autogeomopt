# Sella Optimizer Autoresearch

This repository is an autoresearch harness for improving `algo.py`, a compact molecular geometry optimizer. It follows the spirit of [karpathy/autoresearch](https://github.com/karpathy/autoresearch): keep the benchmark fixed, let an LLM edit one file, run the evaluation, and keep only valid improvements.

During experiments, `algo.py` is the only editable source file. The score is `fitness = mean_rel_steps`, where lower is better. A run is valid only when every molecule converges within the force-call budget and `mean_rel_energy >= 1.0` — on average across all molecules the optimizer must recover at least as much energy lowering as the baseline, so a faster-but-shallower relaxation is invalid. Invalid runs receive `fitness = 1000.0` and must be discarded. `max_final_energy_delta_kcal_mol` (the largest per-molecule final-energy gap above baseline) is logged as a diagnostic.

## Project Layout

- `algo.py` - the optimizer under research and the only file agents should edit during experiments. It is a self-contained vendoring of **Sella 2.5.0** (`order=0`, internal coordinates) and needs no `sella` install.
- `program.md` - the main instructions for the research agent, including the metric contract and search policy.
- `ralph_autoresearch_prompt.md` - the prompt passed to Open Ralph Wiggum. It follows the protocol in `program.md` and scores candidates through remote validation (`scripts/run_remote_experiment.sh`).
- `ralph_autoresearch_template.md` - the default Ralph prompt template. It intentionally omits Ralph's completion promise so the agent does not see the sentinel it would need to print to stop the loop.
- `.cursorignore` - hides `.ralph/` and `logs_autoresearch/` from Cursor Agent so Ralph internals and logs do not leak back into the research prompt.
- `validate.py` and `distributed_validate/` - the fixed Redis-backed evaluator.
- `molecules/` - xTB molecule definitions, XYZ geometries (each carrying its net charge), and the Sella baseline manifests behind the `train` and `valid` splits.
- `scripts/` - installation, worker, Redis, and experiment helpers, plus the two
  autoresearch launchers (`launch_local_codex_remote_validate.sh`,
  `launch_local_claude_remote_validate.sh`).
- `LOCAL_REMOTE_AUTORESEARCH.md` - how to launch a run: agent local, validation on a remote worker pool.

## Installation

From a fresh clone, install Bun, Open Ralph Wiggum, Cursor Agent, Miniforge if needed, and the `autogeomopt` conda environment:

```bash
scripts/install_autoresearch_tools.sh
```

For the exact Linux worker environment:

```bash
conda-lock install -n autogeomopt conda-lock.yml
conda activate autogeomopt
```

If you already manage conda yourself, keep the installation narrower:

```bash
INSTALL_MINIFORGE=0 scripts/install_autoresearch_tools.sh
```

After installation, make sure the local shell can see the tools and activate the environment:

```bash
export PATH="$HOME/.local/bin:$HOME/.bun/bin:$PATH"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate autogeomopt
```

If you use an existing environment instead, it must include `ase`, `jax`, `numpy`, `scipy`, `xtb`, `redis`, `cloudpickle`, and a `redis-server` executable.

## Evaluation

These commands run a single evaluation entirely on the local host — useful as a sanity check, or when you run the whole pipeline on one machine. The autoresearch loop on this branch instead scores candidates on a remote worker pool (see [Launch Autoresearch](#launch-autoresearch)); the same Redis and worker commands below are what you run on the validation host for that setup.

Start Redis:

```bash
scripts/start_redis.sh 6379
```

Start workers:

```bash
scripts/babysit_validate.sh localhost 6379 6379 8 xtb 1.0 false logs_validate python 1 300 2100 32
```

Evaluate the current optimizer:

```bash
scripts/run_experiment.sh baseline
```

`validate.py` appends a structured block to `run.log`; the last JSON line in that block contains `fitness`, `mean_rel_steps`, `mean_rel_energy`, `max_final_energy_delta_kcal_mol`, `converged`, and `is_valid`. During autoresearch, the loop is responsible for appending `results.tsv` and `full_log.md`.

On a remote worker host with this repo cloned and the conda environment active, run:

```bash
scripts/babysit_validate.sh <redis-host> 6379 <local-redis-port> <num-workers> xtb 1.0 false logs_validate python <xtb-threads-per-worker> 300 2100 32
```

Use `scripts/babysit_validate.sh` for worker pools. The babysitter respawns each worker after `max_tasks` optimizations (default `300`) and, as additional guards against xTB worker memory growth, kills any single task that exceeds `task_timeout_seconds` (default `2100`) or `max_task_rss_gb` (default `32`). These are the last three positional arguments shown above; pass `0` to disable any of them.

## Launch Autoresearch

The LLM agent (driven by Ralph) runs locally in this checkout while every
candidate is scored on a **remote** xTB worker pool, so results stay comparable
across a run. Two launchers wire this up, differing only in the agent CLI:

```bash
scripts/launch_local_codex_remote_validate.sh     # Codex
scripts/launch_local_claude_remote_validate.sh    # Claude Code
```

Each preflights the remote Redis, **refuses to start if another loop is already
running against the same remote checkout** — the guard that stops two loops from
silently sharing a worker pool — then launches Ralph with
`ralph_autoresearch_prompt.md` and the completion promise hidden.

Full launch reference, including every override: `LOCAL_REMOTE_AUTORESEARCH.md`.

### Prerequisites

- A **validation host** reachable over SSH, with this repo cloned, the `autogeomopt` conda env, a running Redis, and a babysat xTB worker pool (bring the pool up there with the same `scripts/babysit_validate.sh` command shown in [Evaluation](#evaluation), run on the validation host against its local Redis).
- SSH access from your machine to that host (optionally through a jump host).
- The Ralph CLI (from [Installation](#installation)) and your agent CLI installed locally.
- **The remote checkout on the same commit as this one** — workers import `xtb_molecular_system.py`, `utils.py`, and `convergence.py` from there, and older code ignores the `charge=` line in the XYZ files.

### Run

From a fresh research branch in this checkout:

```bash
git switch -c exp/autoresearch
rm -f results.tsv
scripts/launch_local_codex_remote_validate.sh
```

The launcher prints a log path and writes a PID file under `logs_autoresearch/`.
Stop with the printed `kill $(cat logs_autoresearch/<session>.pid)`, or run
attached with `FOREGROUND=1`. To score a single candidate without starting a
loop, call `scripts/run_remote_experiment.sh "manual validation"` directly.

No hostnames are hard-coded; the remote wiring comes from environment variables, so override them for your environment:

| Variable | Purpose |
|---|---|
| `REMOTE_SSH_HOST` | SSH alias/host used to reach the validation host |
| `JUMP_HOST` | optional SSH jump host in front of `REMOTE_SSH_HOST` |
| `REMOTE_VALIDATE_HOST` | display name of the validation host (used in status messages) |
| `REMOTE_REPO` | path to the evaluator checkout on the validation host |
| `REMOTE_REDIS_PORT` | Redis port on the validation host (default `6379`) |
| `REMOTE_MOLECULES_DIR` | molecules dir the workers resolve XYZ paths against (set for multi-host pools) |
| `CODEX_MODEL` | model passed through Ralph to Codex |
| `ALLOW_REMOTE_RALPH_ACTIVE=1` | start even when a loop is already using the remote pool (share workers intentionally) |

The full override table and the current host topology live in `LOCAL_REMOTE_AUTORESEARCH.md`.

Ralph relaunches the agent after each exit. The template hides the completion promise, while `.cursorignore` and the prompt tell the agent not to inspect Ralph state or log files. The agent edits only `algo.py`, scores candidates with `scripts/run_remote_experiment.sh`, records `results.tsv` and `full_log.md`, commits valid improvements, and discards invalid or worse experiments.
