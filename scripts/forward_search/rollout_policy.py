#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Receding-horizon rollout comparator (Supplementary S10).

For each candidate anchor of the current day the policy samples R uniformly
random feasible continuations of the remaining horizon, scores each one by the
worst member's terminal coverage ratio c_iT = h_iT / M_i (Eq. 3 of the paper),
and commits the candidate with the best mean score. Ties go to the better base
rank. It sees the same state, utilities, and operational graph as MICA.

Settings, fixed before any result was inspected (rollout_protocol.md):
  budgets R        20, 100, 500 rollouts per candidate anchor
  seeds            5 per budget, reported as the median over seeds
  depth            full remaining horizon
  rollout policy   uniform over feasible successors, budget checked at every step
  failures         a rollout without a feasible completion after --max-rejects
                   attempts is discarded and counted; a candidate with no usable
                   rollout scores -inf

This module holds the policy and the read-only interface it queries. The day
loop is in forward_search_simulator.py and the command line in
run_rollout_comparator.py.
"""

import statistics


# ==========================================================================
# interface to the simulator
# ==========================================================================

class InstanceAdapter:
    """Read-only view of one group's decision instance.

    Implemented by `_SamplingAdapter` in forward_search_simulator.py.
    """

    # ---- static instance description ------------------------------------

    def members(self):
        """list of member ids, length n (3 in the frozen protocol)."""
        raise NotImplementedError

    def horizon(self):
        """T, total days (4 in the frozen protocol)."""
        raise NotImplementedError

    def individual_reference(self, member):
        """M_i of Eq. (1) -- best solo total utility over the horizon.
        Computed once at t=1 and held fixed."""
        raise NotImplementedError

    # ---- state-dependent queries ----------------------------------------

    def pool(self, day):
        """list of candidate item ids available on `day`."""
        raise NotImplementedError

    def utility(self, member, item):
        """u_iq under the declared utility model of Eq. (13).
        Must be the SAME model MICA certifies against -- this is what makes
        the comparator same-information."""
        raise NotImplementedError

    def feasible_successors(self, day, prev_item, visited, budget_left):
        """items q in pool(day) such that
             - (prev_item, q) is an arc of the operational graph  [C2]
             - q not in visited                                    [C3]
             - travel(prev_item, q) + cost(q) <= budget_left       [C4]
        `prev_item` is None on the first decision of the horizon.
        Return a list; order does not matter."""
        raise NotImplementedError

    def step_cost(self, day, prev_item, item):
        """travel(day-1, prev_item, item) + cost(item), the amount
        deducted from the remaining budget by committing `item`."""
        raise NotImplementedError

    def base_rank(self, day, item):
        """r(q) of Eq. (11) -- the rank the unmodified base
        recommender assigns to `item` on `day`. 1 = top-ranked."""
        raise NotImplementedError

    def base_score(self, day, item):
        """the base recommender's own score for `item` on `day`,
        used for base-score loss."""
        raise NotImplementedError


# ==========================================================================
# the comparator
# ==========================================================================

class RecedingHorizonRollout:
    """Declared-budget sampled-support policy.

    For each candidate anchor on today's day, sample R uniformly random
    feasible continuations of the remaining horizon, score each by the worst
    member's terminal coverage, and commit the candidate with the best mean
    score. Ties broken by base rank.
    """

    def __init__(self, adapter, budget, rng, max_rejects=200, aggregate="mean"):
        self.a = adapter
        self.R = budget
        self.rng = rng
        self.max_rejects = max_rejects
        assert aggregate in ("mean", "max")
        self.aggregate = aggregate
        self.rollouts_attempted = 0
        self.rollouts_failed = 0

    # -- one random feasible continuation ---------------------------------

    def _sample_continuation(self, day, prev_item, visited, budget_left):
        """Return (list_of_items, ok). Greedy-random forward sampling with
        restart on dead ends; `ok` is False if no completion was found."""
        T = self.a.horizon()
        for _ in range(self.max_rejects):
            items, ok = [], True
            v = set(visited)
            b = budget_left
            p = prev_item
            for s in range(day, T + 1):
                opts = self.a.feasible_successors(s, p, v, b)
                if not opts:
                    ok = False
                    break
                q = opts[self.rng.randrange(len(opts))]
                b -= self.a.step_cost(s, p, q)
                v.add(q)
                items.append(q)
                p = q
            if ok:
                return items, True
        return [], False

    # -- value of a realised continuation ----------------------------------

    def _worst_member_coverage(self, credit, continuation, day):
        worst = float("inf")
        for m in self.a.members():
            M = self.a.individual_reference(m)
            if M <= 0:
                continue
            h = credit.get(m, 0.0) + sum(self.a.utility(m, q) for q in continuation)
            worst = min(worst, h / M)
        return worst if worst < float("inf") else 0.0

    # -- the decision -------------------------------------------------------

    def select(self, day, prev_item, visited, budget_left, credit):
        """Return (chosen_item, diagnostics)."""
        candidates = self.a.feasible_successors(day, prev_item, visited, budget_left)
        if not candidates:
            return None, {"status": "operationally-infeasible"}

        scored = []
        for q in candidates:
            v2 = set(visited)
            v2.add(q)
            b2 = budget_left - self.a.step_cost(day, prev_item, q)
            u_today = {m: self.a.utility(m, q) for m in self.a.members()}
            credit2 = {m: credit.get(m, 0.0) + u_today[m] for m in self.a.members()}

            vals = []
            for _ in range(self.R):
                self.rollouts_attempted += 1
                if day == self.a.horizon():
                    tail, ok = [], True          # nothing left to sample
                else:
                    tail, ok = self._sample_continuation(day + 1, q, v2, b2)
                if not ok:
                    self.rollouts_failed += 1
                    continue
                vals.append(self._worst_member_coverage(credit2, tail, day + 1))

            if not vals:
                score = -float("inf")
            elif self.aggregate == "mean":
                score = statistics.fmean(vals)
            else:
                score = max(vals)
            scored.append((score, self.a.base_rank(day, q), q))

        # highest score, then lowest base rank
        scored.sort(key=lambda t: (-t[0], t[1]))
        best_score, best_rank, best_item = scored[0]
        top = self.a.base_rank(day, candidates[0])
        return best_item, {
            "status": "committed",
            "score": best_score,
            "chosen_base_rank": best_rank,
            "n_candidates": len(candidates),
            "override": 1 if best_rank != 1 else 0,
        }
