# Protocol of the Monte Carlo tree search comparator

Adaptation of Tommasel and Diaz-Pace (RecSys 2024), reference [18] of the paper. Fixed on 2026-08-15, before any tree-search result was inspected. The source does not specify the choices below for the single-anchor setting, so they were declared in advance. This file is an edited copy: the settings are unchanged, and references to internal working files were removed.

## Configuration

Identical to the confirmatory Yelp protocol: k = 10, T = 4, three members, budget multiplier 1.5, the evaluation half of each city (110 groups in Philadelphia, 109 in Tampa), the calibrated margin of each city, and 5 seeds per budget. No result is computed until `validate_rollout_harness.py` reproduces `mica.s5_simulate.run_group()` for every group in both cities.

## Declared choices

1. **Budget.** R in {20, 100, 500} simulations per decision, the budgets of the rollout comparator. This is the total number of simulations spent on one search tree per decision, not R rollouts per candidate; UCT allocates them across candidates.
2. **Value at the leaf.** Worst-member terminal coverage ratio, min_i (h_i / M_i), after rolling the expanded node out to the horizon under a uniform random feasible policy. This is the quantity that the attainability ceiling measures for every other policy.
3. **Re-planning.** A new tree every day, built from the realized state at the start of the day and discarded after the commitment. Every other policy also decides from the realized state of each day.
4. **Exploration constant.** c = sqrt(2) (Kocsis and Szepesvari), since the source reports no tuned constant for this setting.

## Reading fixed in advance

If the adaptation reaches zero irrecoverability at some budget, that is the expected result and confirms that near-exact horizon reasoning can attain the property. If it does not, the result bounds what tree search delivers at these budgets. Neither outcome is reported as a victory for MICA.
