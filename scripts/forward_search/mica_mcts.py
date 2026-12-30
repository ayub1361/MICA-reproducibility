#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Monte Carlo tree search comparator (Supplementary S10), adapted from
Tommasel and Diaz-Pace (RecSys 2024). Settings: mcts_protocol.md.

UCT with c = sqrt(2). The value propagated through the tree is the worst
member's terminal coverage ratio after a uniform random rollout to the horizon,
and the committed anchor is the most-visited child of the root. State access,
rollouts, and the value function come from forward_search_simulator.py and
rollout_policy.py; irrecoverability is measured every day with the same
attainability ceiling as for every other policy.
"""
from __future__ import annotations

import math
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from forward_search_simulator import (  # noqa: E402
    GroupInstance, HORIZON, MODEL_DIR, RHO, TAG, _SamplingAdapter,
    iter_confirmatory_groups, deterministic_base_ranks, select_vista,
    maximize_common_coverage,
)
from rollout_policy import RecedingHorizonRollout  # noqa: E402

PROJECT_SRC = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(PROJECT_SRC))
from mica import s5_simulate as s5  # noqa: E402

UCT_C = math.sqrt(2.0)


class _Node:
    __slots__ = ("day", "prev_item", "visited", "budget_left", "credit",
                "N", "W", "children", "candidates")

    def __init__(self, day, prev_item, visited, budget_left, credit):
        self.day = day
        self.prev_item = prev_item
        self.visited = visited          # frozenset
        self.budget_left = budget_left
        self.credit = credit            # tuple, one value per member, in gi.members order
        self.N = 0
        self.W = 0.0
        self.children = {}              # item -> _Node
        self.candidates = None          # lazily filled: list of items


def _mean(node):
    return node.W / node.N if node.N else 0.0


def mcts_select_root_action(adapter: _SamplingAdapter, gi: GroupInstance, day, prev_item,
                            visited, budget_left, credit_arr, budget, rng, max_rejects=200):
    """Run `budget` UCT simulations from the given real state; return
    (chosen_item, diagnostics). Returns (None, diag) if the root has no
    feasible successor (operational failure)."""
    root_candidates = adapter.feasible_successors(day, prev_item, visited, budget_left)
    if not root_candidates:
        return None, {"status": "operationally-infeasible"}

    root = _Node(day, prev_item, frozenset(visited), budget_left,
                tuple(float(c) for c in credit_arr))
    root.candidates = root_candidates

    rollout_helper = RecedingHorizonRollout(adapter, budget=0, rng=rng,
                                            max_rejects=max_rejects, aggregate="mean")

    for _ in range(budget):
        path = [root]
        node = root
        # ---- selection: descend while every candidate at this node has
        # been tried at least once and the node is not terminal
        while True:
            if node.candidates is None:
                node.candidates = adapter.feasible_successors(
                    node.day, node.prev_item, node.visited, node.budget_left)
            if not node.candidates or node.day > HORIZON:
                break
            untried = [q for q in node.candidates if q not in node.children]
            if untried:
                # ---- expansion: pick one untried candidate (base-rank order,
                # same tie-break RecedingHorizonRollout uses, for determinism)
                untried.sort(key=lambda q: adapter.base_rank(node.day, q))
                item = untried[0]
                cost = adapter.step_cost(node.day, node.prev_item, item)
                new_budget = node.budget_left - cost
                new_visited = node.visited | {item}
                new_credit = tuple(
                    c + adapter.utility(m, item)
                    for c, m in zip(node.credit, gi.members))
                child = _Node(node.day + 1, item, new_visited, new_budget, new_credit)
                node.children[item] = child
                path.append(child)
                node = child
                break
            # fully expanded: UCB1 over children
            logN = math.log(node.N) if node.N > 0 else 0.0
            def ucb(it):
                ch = node.children[it]
                return _mean(ch) + UCT_C * math.sqrt(logN / ch.N) if ch.N else float("inf")
            item = max(node.candidates, key=ucb)
            node = node.children[item]
            path.append(node)

        # ---- simulation: rollout from `node`'s state to the horizon
        if node.day > HORIZON:
            tail, ok = [], True
        else:
            tail, ok = rollout_helper._sample_continuation(
                node.day, node.prev_item, node.visited, node.budget_left)
        if ok:
            credit_dict = dict(zip((m for m in gi.members), node.credit))
            value = rollout_helper._worst_member_coverage(credit_dict, tail, node.day)
        else:
            value = 0.0   # dead end: worst possible value, not discarded silently

        # ---- backpropagation
        for n in path:
            n.N += 1
            n.W += value

    if not root.children:
        # every candidate led to an immediate dead end in every simulation
        best = min(root_candidates, key=lambda q: adapter.base_rank(day, q))
        return best, {"status": "no-child-expanded", "n_candidates": len(root_candidates)}

    best_item = max(root.children, key=lambda it: root.children[it].N)
    top = min(root_candidates, key=lambda q: adapter.base_rank(day, q))
    return best_item, {
        "status": "committed",
        "n_candidates": len(root_candidates),
        "root_children_expanded": len(root.children),
        "override": 1 if best_item != top else 0,
    }


def run_group_mcts_multi(gi: GroupInstance, *, budgets, seeds, max_rejects=200):
    """Like run_group_mcts, but computes vista/horizon_maxmin ONCE per group
    (they do not depend on budget/seed) and reuses that alpha/targets/ceiling
    for every (budget, seed) pair of the mcts arm -- avoiding len(budgets) *
    len(seeds) redundant MILP-heavy vista/horizon_maxmin solves per group.
    Returns a flat list of record dicts; vista/horizon_maxmin rows carry
    budget=None, seed=None."""
    members = gi.members
    day_items, utilities = gi.day_items, gi.utilities
    references = gi.references
    rho, slack = RHO, gi.slack
    popularity = gi.popularity
    base_model, alpha_basis = gi.base_model, gi.alpha_basis
    ops = gi.group_ops
    reach_slack = gi.reach_slack
    robust_margin = gi.robust_margin
    horizon = len(day_items)
    n = len(members)

    ceiling, _, _ = s5.attainability_ceiling_witness(
        members, day_items, utilities, np.zeros(n), references, 0.0, ops)
    ceiling_robust, _, _ = s5.attainability_ceiling_witness(
        members, day_items, utilities, np.zeros(n), references, slack, ops)
    if ceiling is None or ceiling <= 1e-9:
        return [], {"skipped": True, "reason": "zero ceiling"}
    if alpha_basis == "robust" and ceiling_robust is None:
        return [], {"skipped": True, "reason": "robust_ceiling_infeasible"}

    basis = ceiling if alpha_basis == "nominal" else ceiling_robust
    alpha = s5.relative_service_level(max(basis, 1e-6), rho)
    alpha_enforced = alpha
    if robust_margin > 0.0:
        alpha_enforced = float(min(alpha + robust_margin, max(basis, 1e-6)))
    targets = alpha_enforced * references

    def play(name, *, budget=None, seed=None):
        history = np.zeros(n)
        overrides = 0
        irrecoverable = None
        picks: list[str] = []
        pool_items = [list(d) for d in day_items]
        pool_utils = [np.asarray(u, dtype=float) for u in utilities]
        consumed = 0.0
        previous = None
        operational_failure = 0
        rng = random.Random((seed or 0) * 1_000_003 + hash(gi.group_id) % 99991)
        decision_times = []

        for t in range(horizon):
            day_ops = ops.with_state(consumed, t)
            if previous is not None and ops.enabled:
                keep_now, exhausted = day_ops.admissible(
                    previous, pool_items[0], remaining_legs=horizon - t - 1)
                if exhausted:
                    operational_failure = 1
                    break
                if len(keep_now) < len(pool_items[0]):
                    idx = [pool_items[0].index(q) for q in keep_now]
                    pool_items[0] = keep_now
                    pool_utils[0] = pool_utils[0][idx]

            disc_utils = pool_utils
            scores = s5.base_scores_for_day(base_model, pool_items[0], disc_utils[0], popularity)
            problem = s5.build_problem(members, pool_items, disc_utils, history,
                                       targets, scores, slack, day_ops, version=t,
                                       predecessor=previous, visited=picks)
            reachable, reach_status = s5.attainability_ceiling(
                members, pool_items, disc_utils, history, references, reach_slack, day_ops)
            lost = reachable is None and reach_status == "INFEASIBLE"
            if irrecoverable is None and (lost or (reachable is not None
                                                   and reachable < alpha - 1e-9)):
                irrecoverable = t + 1
            ranks, top = deterministic_base_ranks(problem)

            t0 = time.perf_counter()
            if name == "vista":
                result = select_vista(problem, s5.CONFIG)
                choice = result.selected_item if result.selected_item is not None else top
                overrides += int(bool(result.intervention))
            elif name == "horizon_maxmin":
                outcome = maximize_common_coverage(problem, s5.CONFIG, cap_at_one=False)
                choice = outcome.selected_item if outcome.selected_item is not None else top
                overrides += int(choice != top)
            else:  # mcts
                budget_left = ops.total_budget - consumed if ops.enabled and ops.total_budget else float("inf")
                adapter = _SamplingAdapter(gi, t + 1, pool_items, disc_utils, budget_left)
                item, diag = mcts_select_root_action(
                    adapter, gi, t + 1, previous, set(picks), budget_left, history,
                    budget, rng, max_rejects)
                if item is None:
                    operational_failure = 1
                    break
                choice = item
                overrides += diag.get("override", 0)
            decision_times.append((time.perf_counter() - t0) * 1000.0)

            if previous is not None and ops.enabled and ops.geometry is not None:
                consumed += ops.geometry.distance_km(previous, choice)
            previous = choice
            picked = pool_items[0].index(choice)
            credited = disc_utils[0][picked]
            picks.append(str(choice))
            history = history + credited

            next_items, next_utils = [], []
            for layer_items, layer_u in zip(pool_items[1:], pool_utils[1:]):
                keep = [j for j, item2 in enumerate(layer_items) if item2 != choice]
                next_items.append([layer_items[j] for j in keep])
                next_utils.append(layer_u[keep])
            pool_items, pool_utils = next_items, next_utils

        return dict(
            policy=name, group_id=gi.group_id, budget=budget, seed=seed,
            irrecoverable=int(irrecoverable is not None or operational_failure),
            irrecoverable_day=irrecoverable if irrecoverable else 0,
            override_rate=overrides / horizon,
            operational_failure=operational_failure,
            median_decision_ms=float(np.median(decision_times)) if decision_times else 0.0,
        )

    records = [play("vista"), play("horizon_maxmin")]
    for budget in budgets:
        for seed in seeds:
            records.append(play("mcts", budget=budget, seed=seed))
    return records, {"ceiling": ceiling, "ceiling_robust": ceiling_robust, "alpha": alpha}


def run_group_mcts(gi: GroupInstance, *, budget, seed, max_rejects=200):
    """Copy of forward_search_simulator.run_group_extended's day loop (see module
    docstring), restricted to policy in {"vista", "horizon_maxmin", "mcts"} --
    vista/horizon_maxmin are recomputed here too so this file is independently
    checkable against validate_rollout_harness.py's numbers without importing
    forward_search_simulator's own run_group_extended."""
    members = gi.members
    day_items, utilities = gi.day_items, gi.utilities
    references = gi.references
    rho, slack = RHO, gi.slack
    popularity = gi.popularity
    base_model, alpha_basis = gi.base_model, gi.alpha_basis
    ops = gi.group_ops
    reach_slack = gi.reach_slack
    robust_margin = gi.robust_margin
    horizon = len(day_items)
    n = len(members)

    ceiling, _, _ = s5.attainability_ceiling_witness(
        members, day_items, utilities, np.zeros(n), references, 0.0, ops)
    ceiling_robust, _, _ = s5.attainability_ceiling_witness(
        members, day_items, utilities, np.zeros(n), references, slack, ops)
    if ceiling is None or ceiling <= 1e-9:
        return [], {"skipped": True, "reason": "zero ceiling"}
    if alpha_basis == "robust" and ceiling_robust is None:
        return [], {"skipped": True, "reason": "robust_ceiling_infeasible"}

    basis = ceiling if alpha_basis == "nominal" else ceiling_robust
    alpha = s5.relative_service_level(max(basis, 1e-6), rho)
    alpha_enforced = alpha
    if robust_margin > 0.0:
        alpha_enforced = float(min(alpha + robust_margin, max(basis, 1e-6)))
    targets = alpha_enforced * references

    records = []
    for name in ("vista", "horizon_maxmin", "mcts"):
        history = np.zeros(n)
        overrides = 0
        irrecoverable = None
        picks: list[str] = []
        pool_items = [list(d) for d in day_items]
        pool_utils = [np.asarray(u, dtype=float) for u in utilities]
        consumed = 0.0
        previous = None
        operational_failure = 0
        rng = random.Random((seed or 0) * 1_000_003 + hash(gi.group_id) % 99991)
        t_decision_start = time.perf_counter()
        decision_times = []

        for t in range(horizon):
            day_ops = ops.with_state(consumed, t)
            if previous is not None and ops.enabled:
                keep_now, exhausted = day_ops.admissible(
                    previous, pool_items[0], remaining_legs=horizon - t - 1)
                if exhausted:
                    operational_failure = 1
                    break
                if len(keep_now) < len(pool_items[0]):
                    idx = [pool_items[0].index(q) for q in keep_now]
                    pool_items[0] = keep_now
                    pool_utils[0] = pool_utils[0][idx]

            disc_utils = pool_utils
            scores = s5.base_scores_for_day(base_model, pool_items[0], disc_utils[0], popularity)
            problem = s5.build_problem(members, pool_items, disc_utils, history,
                                       targets, scores, slack, day_ops, version=t,
                                       predecessor=previous, visited=picks)
            reachable, reach_status = s5.attainability_ceiling(
                members, pool_items, disc_utils, history, references, reach_slack, day_ops)
            lost = reachable is None and reach_status == "INFEASIBLE"
            if irrecoverable is None and (lost or (reachable is not None
                                                   and reachable < alpha - 1e-9)):
                irrecoverable = t + 1
            ranks, top = deterministic_base_ranks(problem)

            t0 = time.perf_counter()
            if name == "vista":
                result = select_vista(problem, s5.CONFIG)
                choice = result.selected_item if result.selected_item is not None else top
                overrides += int(bool(result.intervention))
            elif name == "horizon_maxmin":
                outcome = maximize_common_coverage(problem, s5.CONFIG, cap_at_one=False)
                choice = outcome.selected_item if outcome.selected_item is not None else top
                overrides += int(choice != top)
            else:  # mcts
                budget_left = ops.total_budget - consumed if ops.enabled and ops.total_budget else float("inf")
                adapter = _SamplingAdapter(gi, t + 1, pool_items, disc_utils, budget_left)
                item, diag = mcts_select_root_action(
                    adapter, gi, t + 1, previous, set(picks), budget_left, history,
                    budget, rng, max_rejects)
                if item is None:
                    operational_failure = 1
                    break
                choice = item
                overrides += diag.get("override", 0)
            decision_times.append((time.perf_counter() - t0) * 1000.0)

            if previous is not None and ops.enabled and ops.geometry is not None:
                consumed += ops.geometry.distance_km(previous, choice)
            previous = choice
            picked = pool_items[0].index(choice)
            credited = disc_utils[0][picked]
            picks.append(str(choice))
            history = history + credited

            next_items, next_utils = [], []
            for layer_items, layer_u in zip(pool_items[1:], pool_utils[1:]):
                keep = [j for j, item2 in enumerate(layer_items) if item2 != choice]
                next_items.append([layer_items[j] for j in keep])
                next_utils.append(layer_u[keep])
            pool_items, pool_utils = next_items, next_utils

        records.append(dict(
            policy=name, group_id=gi.group_id,
            irrecoverable=int(irrecoverable is not None or operational_failure),
            irrecoverable_day=irrecoverable if irrecoverable else 0,
            override_rate=overrides / horizon,
            operational_failure=operational_failure,
            median_decision_ms=float(np.median(decision_times)) if decision_times else 0.0,
        ))
    return records, {"ceiling": ceiling, "ceiling_robust": ceiling_robust, "alpha": alpha}
