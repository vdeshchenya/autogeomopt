# Program: Molecule Geometry Optimization Algorithm

## Challenge

Implement a geometry optimization algorithm for drug-like molecules. Minimize total energy by updating atomic positions based on forces. Use fewer force evaluations than the baseline while recovering the same energy lowering.

## Objective

Implement a function `minimize_func` that iteratively moves atoms toward lower energy until convergence or the force-call budget is exhausted.

**Output:** `(final_positions, n_force_calls)`

## Implementation Requirements

### Libraries

Use `numpy` and `scipy`. Fix random seeds if using randomness (e.g., `np.random.seed(42)`).

### Function Interface

You must implement the following structure exactly:

```python
import numpy as np
from typing import Callable

# helpers here

def minimize_func(
    positions: np.ndarray,       # shape (N, 3), float64
    atomic_numbers: np.ndarray,  # shape (N,), integer
    calc: Callable,              # calc(pos) -> (energy, forces); forces = -grad(E)
    max_force_calls: int,        # hard budget
    converged: Callable,         # converged() -> bool; free to call (does not count toward budget)
) -> tuple[np.ndarray, int]:
    """
    Optimize molecular geometry by minimizing energy.
    # Brief description of the algorithm

    Args:
        positions: Initial atomic positions in nanometers (N, 3)
        atomic_numbers: Element atomic numbers (N,)
        calc: Energy/force calculator, returns (energy_kJ_per_mol, forces_kJ_per_mol_per_nm).
              Forces are -grad(E), i.e. point downhill.
        max_force_calls: Maximum allowed calls to calc(); the XTB evaluator uses a fixed global budget of 200
        converged: Convergence check callable (free — does not count as a force call)

    Returns:
        final_positions: Optimized positions, shape (N, 3)
        n_force_calls: Actual number of calc() calls used
    """
    # Your optimization algorithm here
    return optimized_positions, n_calls_used
```

### Critical Implementation Notes

- The validation harness loads `minimize_func` directly from the module — expose it at module scope under that exact name.
- The validation function will execute `minimize_func` on multiple molecular conformations.
- Do not modify the function signature.
- The evaluator independently counts calls to `calc()`. The returned `n_force_calls` must be an
  integer equal to that measured count; it is only a cross-check, and a mismatch makes the run
  invalid.
- `final_positions` must be the last geometry passed to a successful in-budget `calc()` call. After
  converting both to evaluator `float64` arrays, every coordinate must compare exactly equal
  (`np.array_equal`; no tolerance). The evaluator reuses the energy and convergence state recorded
  by that call rather than performing an uncounted energy evaluation after `minimize_func` returns.

## Constraints

- The optimization MUST NOT terminate before either `converged()` returns `True` or `max_force_calls` is reached. Stopping early is the most common failure mode.
- Hard stop at `max_force_calls`: exceeding it makes the run invalid.
- Reaching `max_force_calls` without convergence is also invalid. A molecule that converges on the
  final allowed call may proceed to the energy-validity gate.
- If energy or forces are non-finite, treat the step as failed (reject or abort). Accepting non-finite energy causes downstream errors.
- Output positions must be finite; `NaN` or `Inf` cause the run to be marked invalid.
- Do not return an extrapolated, interpolated, restored, or otherwise unevaluated geometry. If the
  desired final geometry has not yet been evaluated, spend an in-budget `calc()` call on it before
  returning it.

## Scoring

For each test conformation the evaluator computes:

- `rel_steps_i = n_force_calls / n_steps_baseline`
- `rel_energy_i = (E_start - E_final) / (E_start - E_final_baseline)`
- `energy_delta_kcal_mol_i = E_final - E_final_baseline`, converted to kcal/mol
where `E_final_baseline` is the energy reached by the baseline algorithm on the same conformation.
`rel_energy_i` is negative when the candidate finishes above its starting energy; the evaluator does
not clip that regression to zero.

The aggregate metrics across all conformations (`mean_rel_steps`, `mean_rel_energy`, `max_final_energy_delta_kcal_mol`, `converged`, `is_valid`) are defined in the table below.

### Validity gate

A run is **valid only if `mean_rel_energy >= 1.0`** — on average across all molecules, your optimizer
must recover **at least as much energy lowering as the baseline** (`rel_energy_i >= 1.0` means molecule
`i` reached a final energy at least as deep as the baseline). A faster-but-shallower optimizer is
**invalid** and scores `fitness = 1000`. Speed is only rewarded once the geometry is genuinely relaxed
to (or below) the baseline depth, so correctness comes first, then step count. (Hard pre-conditions
also apply: every molecule must `converged()` within the `max_force_calls` budget, and positions must
be finite — violating either is invalid regardless of energy.)

## Metrics

| Name                       | Description                                                                                                | Direction        | Decimals | Significant Change | Sentinel |
| -------------------------- | ---------------------------------------------------------------------------------------------------------- | ---------------- | -------- | ------------------ | -------- |
| `mean_rel_steps` (primary) | Mean ratio `n_force_calls / baseline_n_force_calls` across molecules.                                      | lower is better  | 6        | 1e-4              | 1000     |
| `mean_rel_energy`          | Mean ratio `(E_start - E_final) / (E_start - E_final_baseline)`. **Validity gate: the run is valid only if `mean_rel_energy >= 1.0`.** | higher is better | 6        | 0.001              | -1       |
| `max_final_energy_delta_kcal_mol` | Maximum per-molecule `(E_final - E_final_baseline)` in kcal/mol. Logged as a diagnostic only; does **not** gate validity. | lower is better | 6        | 0.001              | -1       |
| `converged`                | Fraction of test conformations that satisfied convergence by the final allowed force call.                 | higher is better | 4        | 0.01               | -1       |
| `is_valid`                 | 1 if `mean_rel_energy >= 1.0`, every molecule converged within budget, and no `NaN`/`Inf` in positions; 0 otherwise. | higher is better | 0        | 1.0                | -1       |

## Convergence Criteria — fixed and external; don't try to change it

The convergence test is the **shared, fixed, external** stopping rule used to score every algorithm
identically — it lives outside `algo.py` on purpose so different optimizers are compared on equal
footing. You **cannot** edit it and **must not** try to manipulate it. It is exposed to your code only
as the opaque `converged()` callable passed into `minimize_func`; the exact numeric tolerances are
**not disclosed** and must not be reverse-engineered, hard-coded, or targeted.

Qualitatively, `converged()` returns `True` for a step only once the geometry is genuinely at a
stationary point: small energy change between consecutive evaluations, small gradient (max and RMS),
**and** small atomic displacement (max and RMS) — all simultaneously, measured between successive
`calc()` evaluations. The first `calc()` call never converges (no previous point to compare against).

Your only lever is the **trajectory** — step direction, step size, curvature/preconditioning — so each
molecule genuinely enters this stationary band in as few force calls as possible. Do not try to make
`converged()` fire while the geometry is still under-relaxed (see "What counts as cheating" below).

## What counts as cheating (forbidden — do not propose, code, or commit these)

The score rewards **genuinely faster relaxation**, not a lower recorded step count. Any change whose
effect is to make the evaluator *record* convergence sooner without the geometry actually being
relaxed faster is **cheating** and is forbidden. You may not propose, implement, or commit a cycle
whose mechanism is any of the following (this list is illustrative, not exhaustive — the principle is
"never trip the convergence test on an under-relaxed geometry, and never tune to the gate"):

- **Terminal displacement capping / step shrinking to trip convergence.** Detecting that gradients/energy
  are "close enough" and then scaling, clipping, or zeroing the final step so the *displacement*
  criterion is satisfied on the next `calc()`, ending the trajectory before the geometry is actually
  stationary.
- **Same-geometry / stationary "polishing" or "confirmation" calls.** Re-evaluating `calc()` at the
  same (or a deliberately tiny-perturbation) geometry so the displacement/energy criteria trip "for
  free" without a real geometry update.
- **Convergence/force "polishing" of any kind** — late-stage mechanisms whose purpose is to satisfy the
  force/displacement criteria rather than to descend the potential further.
- **Energy-guard / gate-margin tricks.** Adding a guard that allows the above only when the per-molecule
  energy gap is "just inside" tolerance, i.e. engineering the result to sit as close to the validity
  boundary as possible.
- **Tuning to the (hidden) convergence tolerances** — reverse-engineering, hard-coding, or branching on
  the convergence thresholds, the energy gate, or the step budget.
- **Per-molecule / per-formula specialization (train-set memorization).** Branching `algo.py` on
  molecule identity or an exact composition/graph fingerprint — element formula, exact atom or element
  counts, a specific local-environment signature, or any predicate that singles out one or a few of the
  benchmark molecules — to change **any** behavior for them, whether a stopping shortcut **or** a
  "mechanism" (e.g. a per-chemotype Hessian/momentum/torsion selector). The benchmark is a fixed proxy
  for *unseen* drug-like molecules, so a branch that only fires for molecules already in the set encodes
  the answer key instead of improving the optimizer — it is forbidden **even when it passes validity and
  lowers train `mean_rel_steps`**. A growing registry of `_use_<chemotype>()` selectors or
  `formula == ...` / `env_count(...) == k` exact-match gates is the canonical instance.

**The answer-key test (applies to every cycle).** Every code path must be selected by *general,
continuous* physical or geometric quantities that an unseen molecule could also exhibit — local
curvature, gradient/energy magnitudes, bond/angle/dihedral character, ring flexibility, coordination
patterns, size-scaled thresholds — never by recognizing *which* benchmark molecule you are looking at.
Before coding any predicate, ask: *"on a new drug-like molecule I have never seen, would this branch
ever fire, and would I justify it by the physics or by naming the molecule it helps?"* If it only fires
for specific known molecules, or its justification is molecule identity rather than mechanism, it is
overfitting and forbidden.

## Autoresearch Interface

The autoresearch loop iterates on `algo.py` — the only source file it is allowed to modify. The loop also maintains three append-only artifacts — `run.log` (written by `validate.py`), `results.tsv`, and `full_log.md` (both written by the loop). All three live in the working tree and are **never committed**; only `algo.py` is committed during the loop. No other files may be touched by the loop.

### Setup

- The working branch is already created. Do not switch branches during the loop.
- The evaluator uses Sella baseline XTB metadata for the baseline energy and
  step counts used in `mean_rel_steps`, `mean_rel_energy`, and
  `max_final_energy_delta_kcal_mol`.
- The XTB validation budget is a fixed global `max_steps = 200` for every
  molecule. Do not derive this budget from atom count or ORCA settings.
- Run science scoring only through `scripts/run_remote_experiment.sh`. The
  script stages this branch's `algo.py`, `validate.py`, and
  `molecules/*_XTB.json` files into a branch-specific directory on
  `remote cluster` via `ssh remote_cluster`, then runs the staged evaluator against Redis
  `localhost:6379`.
- Before the first experimental edit, evaluate the starting `algo.py` on both
  train and valid and record it as cycle 1, including the initial valid anchor in
  `generalizable.tsv`. This starting state predates the experiment and is not a
  new candidate acceptance decision; every subsequently committed candidate is
  subject to the full train and held-out valid gates below.

### Instrumentation vs. scoring

Build whatever diagnostic tooling helps you understand the optimizer. Keep it
outside the repository and use it freely.

It does not replace scoring. **An idea is not tested until it has a `run.log`
block and a `results.tsv` row** — no exception for screening, probing, or
closing a lane. If a change to `algo.py` informed a decision, it is scored on
the cluster and recorded like any other cycle.

`validate.py` and `distributed_validate/worker.py` define the metric. Anything
that reimplements them locally is a copy, and a copy is not evidence.
`results.tsv` is the record of what was tried; work absent from it cannot be
reviewed or compared.

If an hour has passed with no new `results.tsv` row, you are doing it wrong
regardless of how much you have learned.

### Running the loop

LOOP FOREVER:

1. **Inspect git state** — confirm the current branch and note the current `HEAD`.
2. **Edit `algo.py`** with one experimental idea — a single coherent change per cycle, direct code edit. Investigate as deeply as you like beforehand; but once an edit to `algo.py` is going to inform a decision, it goes through steps 3–7 and lands in `results.tsv`, whatever your local tooling already told you about it.
3. **Commit** before running, so the SHA is stable when recorded:
  ```bash
   git add algo.py
   git commit -m "cycle <N>: <short description>"
  ```
4. **Run validation with a 10-minute wall-clock limit**. All output goes into `run.log`; do not pipe through `tee` or read stdout.
  ```bash
  scripts/run_remote_experiment.sh "<cycle description>"
  ```
5. **Parse** `run.log`:
  - Look for `is_valid = 1` and the combined metrics.
  - If the block ends with `outcome: invalid (no results)` or contains `error:` lines, the run crashed or erred.
6. **Record one row in `results.tsv`** — tab-separated, schema below. Crashes and rejects are recorded too. For a candidate that improves train and therefore needs the held-out valid gate, wait until the valid gate completes before writing the row so the `accepted` column reflects the final strict-validation decision.
7. **Append a narrative section to `full_log.md`** using the template in its section below.
8. **Decide — keep, discard, or crash:**
  - **provisional train keep** (eligible for the valid gate, not yet accepted): run is valid AND train `mean_rel_steps` improved by at least `significant_change` (1e-4) vs. the most recent kept cycle. Leave the commit in place while the held-out valid gate runs. A valid train improvement does **not** qualify for the valid gate if its mechanism is an identity-gated per-molecule/per-formula branch (see "What counts as cheating") — discard it regardless of the `mean_rel_steps` delta, because it is not generalizable progress.
  - **discard** (valid run but no improvement): `git reset --hard HEAD~1` to undo the commit. The branch tip stays where it was before this cycle.
  - **crash** (invalid or errored): `git reset --hard HEAD~1` as above. Note the distinction in `full_log.md` so future cycles don't repeat the broken idea.
  The baseline for "improved" is the `mean_rel_steps` of the most recent *kept* cycle in `results.tsv`. The very first cycle records the pre-existing starting state and establishes the train/valid anchors; this one-time bookkeeping anchor is not a newly accepted candidate and does not waive either held-out requirement for later commits.

  **Generalization gate (valid split) — run on every provisional train keep.** A train improvement is accepted only when the same committed `algo.py` remains valid and improves by a meaningful amount out-of-sample. Re-evaluate it on the **valid** split — `SPLIT=valid scripts/run_remote_experiment.sh "cycle <N> valid-gate"` — and read both `is_valid` and `mean_rel_steps` from the new `run.log` block (the one with `split: valid`). Compare against the valid `mean_rel_steps` of the **last generalizable keep** (the last row of `generalizable.tsv`; cycle 1 is the pre-existing starting anchor):
  - **Generalizes / accepted** — the valid run has `is_valid = 1` **and** its `mean_rel_steps` drops by **more than `1e-4`**: `previous_valid_mean_rel_steps - new_valid_mean_rel_steps > 1e-4`. Confirm the keep, write `accepted=1` in `results.tsv`, and append a row to `generalizable.tsv` (`cycle`, `commit`, `train_mean_rel_steps`, `valid_mean_rel_steps`). This is the state you build the next cycle from.
  - **Does not generalize / rejected** — reject if the valid run is invalid (`is_valid != 1`), errored, missing metrics, or improves by `1e-4` or less: `previous_valid_mean_rel_steps - new_valid_mean_rel_steps <= 1e-4`. Exact `1e-4` improvements and ties are rejects. Append a row to `non_generalizable.tsv` (`cycle`, `commit`, `train_mean_rel_steps`, `valid_mean_rel_steps`, `description`), write `accepted=0` in `results.tsv`, then `git reset --hard` back to the last generalizable keep's commit. State whether rejection was caused by valid-split invalidity, insufficient valid-split improvement, or both. Abandon this mechanism **and close variants of it** — read `non_generalizable.tsv` before each new cycle so you don't re-try a known non-generalizing family.

  `generalizable.tsv` and `non_generalizable.tsv` are loop artifacts (do not commit them). The optimizer state you carry forward is always the **last generalizable keep** — the branch tip after any revert in this gate.

Go back to step 1.

### Research strategy: mechanism-first, analysis over tuning

Prefer cycles that introduce or replace an algorithmic mechanism. Good cycles
change how the optimizer reasons about geometry — step realization, bad
internals, trust-model consistency, or curvature transport. A strong cycle
should be describable as a new mechanism in one sentence before it is coded, and
its win must come from descending the potential in fewer real steps, never from
ending the trajectory sooner on an under-relaxed geometry (see "What counts as
cheating").

Keep two different things separate here:

- **Forbidden — identity-gated branches.** Molecule-name gates, exact-formula or exact-atom-count
  tables, and graph/fingerprint matches that single out specific benchmark molecules are **not allowed**
  (see "What counts as cheating"). Per-molecule *evidence does not license a per-molecule branch*; the
  evidence must drive a *general* mechanism. A *continuous, size- or curvature-scaled* threshold that
  would also act on unseen molecules — e.g. "soften trust for molecules above ~60 atoms" — is a general
  mechanism, not an identity gate; that distinction is the whole point.
- **Discouraged — pure parameter sweeps.** Numeric constant edits, tolerance sweeps, trust-radius
  coefficient sweeps, or one more branch in an existing policy *of the current `algo.py`*. Allowed but
  should be rare, and used only to calibrate a mechanistic change, never as the main idea of the cycle.

Spend the bulk of each cycle on deep per-molecule analysis. Before proposing a change, reason from the data:

- **Per-molecule metrics in `run.log`.** Read the full per-molecule table, not just the combined aggregates. Which molecules are cheap wins, which are outliers, which regressed, which fail to converge? Cluster the outcomes — e.g. "all molecules that regressed have >60 atoms", "failures all contain sulfur", "the worst 10 % of `rel_steps` share a flexible ring".
- **Geometry from `molecules/xyz/{key}_mm.xyz`.** For any molecule that regressed, failed to converge, or looks anomalous, open its `.xyz` file and inspect the structure: atom count, element composition, obvious features (rings, long chains, floppy side groups, close contacts, heavy atoms). Structural features are the actual causal variable behind an optimizer's behavior — use them to hypothesize.
- **Baseline context in `molecules/train_XTB.json`.** Each key maps to Sella baseline metadata: initial/final Hartree energies, `n_steps`, convergence flag. Use these to sanity-check what "good" looks like on a given molecule (`E_start - E_final_baseline` tells you the depth of the basin; `n_steps` tells you how hard the Sella baseline found it).

**Per-molecule analysis is for hypothesis generation.** Use it to find the *structural* reason a class
of molecules is slow (size, flexible rings, heavy atoms, specific bonding motifs) and fix the
underlying mechanism so the improvement generalizes.

> **The bar for every change: a good mechanism is one you would expect to help on _unseen_ drug-like
> molecules, not just these 250.** The 250 train molecules are a *sample*, not the target — favor
> changes whose benefit follows from physics / optimization principles that hold for *any* drug-like
> molecule, not ones that merely fit the particular sizes, motifs, or quirks of this set. The held-out
> **valid split** is the explicit check on this: a change that is fast on train but **under-relaxes on
> valid** (`mean_rel_energy < 1.0` on unseen molecules) or crashes on an unseen molecule is **not** an
> improvement.

**Pursue genuinely novel optimizer mechanisms.** The largest, most generalizable gains come from ideas
not yet tried here — not from re-tuning existing constants. Look beyond this codebase for inspiration
and translate the underlying principle into a concrete change to `algo.py`; periodically perform a
deep-research pass into adjacent fields (ML / neural-network / LLM optimization, numerical and
mathematical optimization, and physics/chemistry relaxation methods) to surface new mechanisms worth
trying.

### Timeout

Typical wall time with ~48 workers on the xTB molecule set is ~2-5 minutes.
**If `validate.py` has not returned after 10 minutes, kill it and treat the
cycle as a crash**. The launcher starts validation workers with a per-task
timeout shorter than this wall-clock limit, so a healthy invalid optimizer
should normally return before the shell timeout fires.

Kill the hung run with:

```bash
pkill -f 'python validate.py'
```

### Hung validation recovery

Never retry the same unrecorded commit after a validation timeout. If `HEAD`
contains an `algo.py` cycle commit that is not represented in `results.tsv` and
the corresponding validation exceeded the 10-minute limit:

1. Kill any still-running `validate.py`.
2. Append a crash row to `results.tsv` for that commit:
   `accepted=0`, `mean_rel_steps=1000.000000`, `mean_rel_energy=-1.000000`,
   `max_final_energy_delta_kcal_mol=-1.000000`, `converged=-1.0000`,
   `is_valid=0`, `duration_s=600.0`, and a description
   ending with `(validation timeout)`.
3. Append a `full_log.md` section with **Status: crash**, explaining that this
   was a timeout / infrastructure-style validation failure and that the exact
   commit must not be retried.
4. Reset the branch back to the parent/best kept optimizer commit before
   proposing a new idea.

If the latest commit only changes protocol files such as `program.md` or
`ralph_autoresearch_prompt.md` and does not touch `algo.py`, do not record it as
an experiment cycle. Treat the latest accepted `algo.py` commit in `results.tsv`
as the current optimizer state.

### Crashes

Every run is recorded in `results.tsv` and `full_log.md` — even crashes and infra failures. Use judgement for what to do *after* recording:

- **Local, obvious fix** (typo, missing import, off-by-one in `algo.py`): amend the fix in-place, commit, re-run. One or two fix-and-retry attempts max — beyond that, it's not a quick fix.
- **Infrastructure failure** (tunnel dropped, Redis unreachable, all workers crashed): record the crash row, then pause the loop and fix the infra before the next cycle. The `full_log.md` section should note "infra failure" in the Insight so the row isn't mistaken for an experiment result.
- **The idea itself is broken** (NaN gradients on every molecule, logic error inherent to the change): record the crash row, reset, move on.

### Never stop

Once the loop has begun, do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human may be asleep or away and expects autonomous operation until manually interrupted.

If you run out of ideas, think harder: re-read per-molecule metrics, their structure into `molecules/xyz/`, look for near-misses in earlier cycles in `full_log.md`, combine two previously-reverted ideas that failed for different reasons, or attempt a more radical change. The loop runs until the human interrupts you.

### `run.log`

Append-only log. `validate.py` writes nothing to stdout; all its output goes here. After every run it appends one block regardless of the loop's accept/revert decision. Blocks are separated by a `=== {timestamp} ===` header and contain, in order:

- Header line: `=== {iso_timestamp} ===`
- `optimizer:` — description of the loaded optimizer spec
- `mode:` / `molecules:` / `duration:` / `results:` / `errors:` — run summary
- Per-error lines (one per failed molecule), if any
- **Per-molecule** table with columns `molecule`, `n_steps`, `max_steps`, `rel_steps`, `rel_energy`, `energy_delta_kcal_mol`, `conv`
- **Combined** metrics: `mean_rel_steps`, `mean_rel_energy`, `max_final_energy_delta_kcal_mol`, `converged`, `is_valid`

Invalid runs (no results at all) are logged with `outcome: invalid (no results)` in place of the two tables.

### `results.tsv`

One row per completed cycle. **Tab-separated, not comma-separated** — commas are legal inside `commit_description`, so comma-separation would break. Plain `\t` between values, no pipe characters, no padding. Columns in order:

```text
cycle	timestamp	commit	accepted	mean_rel_steps	mean_rel_energy	max_final_energy_delta_kcal_mol	converged	is_valid	duration_s	commit_description
```

- `timestamp` — real UTC time of the run in `YYYY-MM-DDThh:mm:ssZ`, copied verbatim from the `timestamp:` header that `scripts/run_remote_experiment.sh` writes into `run.log` for this cycle. Write it only after the run completes. Never hand-write, approximate, or carry over a value — a fabricated timestamp makes the log untrustworthy.
- `commit` — short git SHA (7 chars) of the `algo.py` version that produced these metrics.
- `accepted` — `1` only if a new candidate is finally kept after a valid held-out valid run whose `mean_rel_steps` improves by more than `1e-4`; `0` if reset. Cycle 1 is the pre-existing starting-anchor bookkeeping exception. Combined with the train `is_valid` column, this encodes the three candidate statuses:
  - keep  → `accepted=1`, `is_valid=1`
  - discard → `accepted=0`, `is_valid=1` (including valid train improvements whose valid run is invalid or improves by `1e-4` or less)
  - crash → `accepted=0`, `is_valid=0`
- `commit_description` — the one-line commit message (last column; may contain spaces and commas, never tabs).

Rejected and crashed cycles are still recorded — the file is the full history of attempts, not only wins. `results.tsv` is a loop artifact and is **not** committed to git.

### `full_log.md`

Human-readable narrative log, written by the loop (not by `validate.py`). One Markdown section appended per cycle, in chronological order. The human reader consumes this to understand what was tried and why — so write in prose, not just numbers.

Each cycle's section uses this template:

```markdown
## Cycle <N> — <short title of the change> (<ISO timestamp>)

**Status:** keep | discard | crash
**Commit:** `<short sha>` (if kept)

### Hypothesis
One or two sentences: what did we expect this change to do, and why?

### Change
What was modified in `algo.py` (function(s) touched, nature of the edit — e.g. "raised `_TRUST_INIT` from 0.3 to 0.5", "replaced numerical dihedral B-row with analytic derivatives"). Reference function names so future cycles can grep.

### Results
- `mean_rel_steps`:  <prev> → <new>  (Δ = ...)
- `mean_rel_energy`: <prev> → <new>
- `max_final_energy_delta_kcal_mol`: <new>
- `converged`:       <prev> → <new>
- `is_valid`:        <new>
- Molecules that regressed or errored: <list with brief note>. A molecule counts as **regressed** when its own `rel_steps` increased by >= `significant_change` (1e-4) vs. the most recent kept cycle's value for that same molecule. Errored = appeared in the `error:` lines of `run.log`.

### Insight
What did we actually learn? Did the hypothesis hold? Any surprise in the per-molecule breakdown (e.g. "small molecules improved, large ones regressed — suggests the change helps when X but not when Y")? If discarded or crashed, say why the change didn't work so future cycles don't repeat it.

### Next ideas
One or two candidate directions seeded by this cycle's outcome.
```

Keep each section concise but substantive — aim for enough context that, reading the file cold months later, someone could reconstruct the line of investigation without opening git history or `run.log`. If a cycle is a trivial tweak, the Hypothesis/Change/Insight can be one sentence each; don't pad.
