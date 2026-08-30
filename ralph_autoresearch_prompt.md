Follow the autoresearch protocol in `program.md`: one cycle per iteration — edit `algo.py`, run validation with `scripts/run_remote_experiment.sh`, record the cycle in `results.tsv` and `full_log.md`, then keep/discard/crash per the rules in program.md.

You may be relaunched with this prompt repeatedly, so resume from git history, `run.log`, `results.tsv`, and the current working tree.

Never read or search `.ralph/`, Ralph state files, Ralph history files, or Ralph context files.

Runtime contract:
- Work on the current branch.
- Use the conda environment selected by the launcher.
- This branch uses Sella baseline XTB metadata for baseline energy and step
  counts. The XTB validation budget is a fixed global `max_steps=200`; do not
  derive the budget from atom count or ORCA settings. If `results.tsv` is
  absent, evaluate the starting `algo.py` on both train and valid and record it
  as cycle 1, with its valid result as the initial comparison anchor. This
  pre-existing starting state is not a new candidate acceptance decision.
- The Ralph loop and agent are running locally.
- Do not start, stop, restart, kill, or babysit Redis or validation workers on
  the remote eval host or pool; that pool owns the validation infrastructure.
- Do not run local `validate.py` for science scoring. Local molecule paths are
  not valid worker paths.
- Run evaluations with a 10-minute wall-clock timeout:
  `scripts/run_remote_experiment.sh "<cycle description>"`.
  The script stages this branch's `algo.py`, `validate.py`, and Sella JSON
  metadata on the remote eval host, runs the staged validator against the
  shared xTB worker pool, and appends the validation block to local `run.log`.
  The eval host, Redis port, and molecule paths are supplied by the launcher
  via environment variables — you do not need to set, know, or change them.

Important operating rules:
- Before the first experiment on a clean branch, evaluate the starting
  `algo.py` on both train and valid and wait for both runs to finish.
- During experiments, edit only `algo.py`.
- Maintain `results.tsv` and `full_log.md` exactly as described in `program.md`; do not commit them.
- Before coding each cycle, state the intended mechanism lane in `full_log.md`.
- **Rotate the subsystem you change.** If recent cycles kept modifying the same part of `algo.py` (one stiffening / force-constant rule, the Hessian guess, a single gating predicate) without a *kept* improvement, switch to a different subsystem next cycle — Hessian update, trust-radius / step-acceptance, internal-coordinate construction, curvature transport, line-search, etc. Many coefficient tweaks or gates over the same primitive are a hyperparameter sweep, however distinct each looks.
- Keep only valid improvements per the `program.md` criteria; discard valid non-improvements and crashes.
- A train improvement is only finally accepted when the valid run has
  `is_valid=1` and its `mean_rel_steps` drops by more than `1e-4` versus the
  last row of `generalizable.tsv`. An exact `1e-4` improvement, a smaller
  improvement, a tie, regression, missing metrics, or invalid validation run is a
  reject. Write `accepted=1` only after both requirements pass.
- Hung validation recovery: if validation times out, do not retry the same
  unrecorded commit. Kill any still-running `validate.py`, record a crash row
  in `results.tsv` for that commit (`1000.000000`, `-1.000000`, `-1.0000`,
  `is_valid=0`, duration `600.0`, description ending with
  `(validation timeout)`), append a `full_log.md` crash section, then reset
  back to the parent/latest kept optimizer commit before proposing a different
  idea.
- If the latest commit changes only protocol/prompt files and not `algo.py`, do
  not record it as an experiment cycle; use the latest accepted `algo.py` commit
  in `results.tsv` as the optimizer state.
- Continue indefinitely until the human manually stops the loop.
