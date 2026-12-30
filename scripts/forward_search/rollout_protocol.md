# Protocol of the rollout comparator

Fixed on 2026-08-10, before any rollout result was inspected and after `validate_rollout_harness.py` had reproduced the main simulator on all 219 evaluation groups. This file is an edited copy: the settings are unchanged, and references to internal working files were removed.

## Settings

- **Rollout budgets R**: 20, 100, 500 samples per candidate anchor.
- **Seeds**: 5.
- **Cities**: Philadelphia and Tampa.
- **Depth**: full remaining horizon, no truncation, no value network.
- **Rollout policy**: uniform over feasible successors, with the budget checked at every step (`RecedingHorizonRollout._sample_continuation`).
- **Value of a rollout**: minimum over members of the terminal coverage ratio c_iT = h_iT / M_i (Eq. 3), computed by `RecedingHorizonRollout._worst_member_coverage`.
- **Action rule**: the candidate with the highest mean rollout value (`--aggregate mean`). The variant that takes the maximum was not run.
- **Tie-break**: base recommender rank, ascending.
- **Failure handling**: if no feasible completion is found within `--max-rejects` (200) attempts, the rollout is discarded and counted; a candidate without a usable rollout is scored -inf.
- **Outcome measures**: group irrecoverability, intervention rate, base-score loss, median decision time, rollout failure rate.

## Reading fixed in advance

If the comparator reaches zero irrecoverability at some budget, that is the expected result and confirms that near-exact horizon reasoning can attain the property. If it does not, the result bounds what sampled support delivers at these budgets. Neither outcome is reported as a victory for MICA.

## Implementation notes

1. The day loop is `forward_search_simulator.run_group_extended()`, which follows `mica.s5_simulate.run_group()` and calls the same `attainability_ceiling(...)` every day. A check on the final credit alone could not measure irrecoverability in the same way.
2. Random numbers are drawn from a stream per seed, day, and group, so groups are independent samples under a given seed. The stream uses Python's `hash()` of the group identifier; set `PYTHONHASHSEED` for identical draws across processes. Its value was not recorded for the reported runs, so a rerun can differ slightly from the published figures. The tree-search code draws its random numbers in the same way.
