#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Loader and per-group day loop for the forward-search comparators.

`run_group_extended()` follows the day loop of `mica.s5_simulate.run_group()`,
restricted to MICA ("vista") and the horizon max-min control
("horizon_maxmin"), and adds the branch "rollout". All branches share the same
admissibility test, the same daily attainability ceiling, and the same budget
and history bookkeeping, so irrecoverability is measured in the same way as for
every other policy. The rollout policy itself is
`rollout_policy.RecedingHorizonRollout`; `_SamplingAdapter` gives it a
read-only view of the pools and utilities of the current day.

`validate_rollout_harness.py` checks that MICA and the control obtain the same
result here and in `mica.s5_simulate.run_group()` for every evaluation group.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_SRC = Path(__file__).resolve().parents[2] / "src"
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from mica import s5_simulate as s5          # noqa: E402
from mica.entitlements import prepare_entitlements   # noqa: E402
from mica.exp_utilities import (               # noqa: E402
    build_utility_matrix, category_matrix, content_profiles,
)
from mica.milp import maximize_common_coverage  # noqa: E402
from mica.policy import deterministic_base_ranks, select_vista  # noqa: E402
from mica.scenario_ops import CityGeometry      # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from rollout_policy import InstanceAdapter, RecedingHorizonRollout  # noqa: E402

PROCESSED_DIR = PROJECT_SRC.parent / "data" / "processed"
MODEL_DIR = PROJECT_SRC.parent / "models"
TAG = "pre_pandemic"
MEMBERS_N = 3
HORIZON = 4
POOL_SIZE = 20
RHO = 0.90
BLEND = 0.5
SEED = 42
ALPHA_BASIS = "robust"
BASE_MODEL = "utilitarian"
ROBUST_MARGIN = 0.0
GAMMA = 1.0

CANON_DIR = Path(__file__).resolve().parent
CANON_FILES = {"Philadelphia": CANON_DIR / "canon_eval_phl.csv",
               "Tampa": CANON_DIR / "canon_eval_tampa.csv"}


# ==========================================================================
# per-city / per-group loading -- replicates s5_simulate.main(), lines
# 1407-1623, for the exact confirmatory-run configuration (verified against
# the provenance files of that run for both cities).
# ==========================================================================

class GroupInstance:
    """Everything one group needs: raw inputs plus the objects run_group()
    itself would derive from them (group_ops, references)."""

    __slots__ = ("group_id", "members", "day_items", "utilities", "references",
                 "group_ops", "slack", "reach_slack", "popularity", "base_model",
                 "alpha_basis", "robust_margin", "gamma")

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def _load_canon_ids(city):
    path = CANON_FILES[city]
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return {line.strip() for line in fh if line.strip()}


def _load_city_frame(city):
    slug = city.lower().replace(" ", "_")
    cdir = PROCESSED_DIR / "cities"
    groups = pd.read_parquet(cdir / f"groups_{slug}_{TAG}_n{MEMBERS_N}.parquet")
    pois = pd.read_parquet(cdir / f"pois_{slug}_{TAG}.parquet")
    train = pd.read_parquet(PROCESSED_DIR / f"reviews_train_{TAG}.parquet")
    ub = pd.read_parquet(MODEL_DIR / f"user_bias_{TAG}.parquet").set_index("user_id")["user_bias"]
    ib = pd.read_parquet(MODEL_DIR / f"item_bias_{TAG}.parquet").set_index("business_id")["item_bias"]
    gm = json.loads((MODEL_DIR / f"predictor_meta_{TAG}.json").read_text(encoding="utf-8"))["global_mean"]

    calib_path = s5._resolve_offset_path(MODEL_DIR, TAG, slug, MEMBERS_N, HORIZON)
    calib_blob = json.loads(calib_path.read_text(encoding="utf-8"))
    slack = float(calib_blob["trajectory_offset_total"])
    reach_slack = slack  # reach_slack_mode == "contract" in the confirmatory run

    geometry = CityGeometry.from_frame(pois)
    ops = s5.OpsSettings(geometry, enabled=True, k_nearest=10,
                         max_km=None, budget_multiplier=1.5)

    members_all = set()
    for row in groups["members"]:
        members_all.update(list(row))
    cats = category_matrix(pois)
    item_vectors, user_vectors = content_profiles(train, cats, members_all)

    counts = train["business_id"].value_counts()
    pop = pois["business_id"].map(counts).fillna(0.0)
    pop = (pop - pop.min()) / max(1e-9, float(pop.max() - pop.min()))
    popularity = dict(zip(pois["business_id"], pop.astype(float)))
    poi_ids = pois["business_id"].to_numpy()

    return dict(groups=groups, pois=pois, gm=gm, ub=ub, ib=ib,
               item_vectors=item_vectors, user_vectors=user_vectors,
               popularity=popularity, poi_ids=poi_ids, ops=ops, slack=slack,
               reach_slack=reach_slack)


def iter_confirmatory_groups(city):
    """Yield a GroupInstance for every canonical evaluation group of `city`,
    replaying the exact draw sequence s5_simulate.main() uses (single shared
    RNG stream over the FULL roster, filtered to the eval half only after
    the draw -- see s5_simulate.py:1513-1520 for why order matters)."""
    canon_ids = _load_canon_ids(city)
    ctx = _load_city_frame(city)
    rng = np.random.default_rng(SEED)

    n_yielded = 0
    for _, row in ctx["groups"].iterrows():
        gid = str(row["group_id"])
        members = list(row["members"])
        matrix = build_utility_matrix(members, ctx["pois"], ctx["gm"], ctx["ub"],
                                      ctx["ib"], ctx["item_vectors"], ctx["user_vectors"], BLEND)
        day_items, utilities = s5.sample_days(rng, ctx["poi_ids"], matrix, HORIZON, POOL_SIZE)
        if gid not in canon_ids:
            continue

        group_ops = ctx["ops"].freeze([list(d) for d in day_items])
        scenario = s5.make_scenario(members, day_items, utilities, group_ops)
        entitlement = prepare_entitlements(scenario, 1.0, config=s5.CONFIG,
                                           gamma=GAMMA, category_of=None)
        references = np.asarray(entitlement.solo_attainable, dtype=float)
        if references.min() <= 1e-9:
            raise RuntimeError(f"group {gid}: zero solo reference -- should have "
                               "been excluded upstream, canon list is stale")

        yield GroupInstance(
            group_id=gid, members=members, day_items=day_items, utilities=utilities,
            references=references, group_ops=group_ops, slack=ctx["slack"],
            reach_slack=ctx["reach_slack"], popularity=ctx["popularity"],
            base_model=BASE_MODEL, alpha_basis=ALPHA_BASIS,
            robust_margin=ROBUST_MARGIN, gamma=GAMMA,
        )
        n_yielded += 1
    if n_yielded != len(canon_ids):
        raise RuntimeError(f"{city}: yielded {n_yielded} groups, expected "
                           f"{len(canon_ids)} canonical eval groups")


# ==========================================================================
# sampling adapter -- read-only view for RecedingHorizonRollout's internal
# hypothetical continuations, bound to one real day's live loop state.
# ==========================================================================

class _SamplingAdapter(InstanceAdapter):
    def __init__(self, gi: GroupInstance, today_1indexed, pool_items, pool_utils,
                budget_left_today):
        self.gi = gi
        self.today = today_1indexed          # absolute 1-indexed day being decided
        self.pool_items = pool_items          # [today, today+1, ...] item-id layers
        self.pool_utils = pool_utils          # matching utility blocks (n_items, n_members)
        self._rank_cache = {}
        self._score_cache = {}

    def members(self):
        return self.gi.members

    def horizon(self):
        return HORIZON

    def individual_reference(self, member):
        return float(self.gi.references[self.gi.members.index(member)])

    def pool(self, day):
        k = day - self.today
        if k < 0 or k >= len(self.pool_items):
            return []
        return self.pool_items[k]

    def utility(self, member, item):
        # gamma == 1.0 in the confirmatory config, so pool_utils IS disc_utils;
        # utility is read straight from the layer the item is actually in.
        for k in range(len(self.pool_items)):
            if item in self.pool_items[k]:
                idx = self.pool_items[k].index(item)
                m_idx = self.gi.members.index(member)
                return float(self.pool_utils[k][idx, m_idx])
        raise KeyError(f"item {item!r} not in any live layer from day {self.today}")

    def _hyp_day_ops(self, day, budget_left):
        consumed = self.gi.group_ops.total_budget - budget_left
        return self.gi.group_ops.with_state(consumed, day - 1)

    def feasible_successors(self, day, prev_item, visited, budget_left):
        k = day - self.today
        if k < 0 or k >= len(self.pool_items):
            return []
        candidates = [q for q in self.pool_items[k] if q not in visited]
        if prev_item is None:
            return candidates
        day_ops = self._hyp_day_ops(day, budget_left)
        kept, exhausted = day_ops.admissible(prev_item, candidates,
                                            remaining_legs=HORIZON - day)
        return [] if exhausted else kept

    def step_cost(self, day, prev_item, item):
        if prev_item is None:
            return 0.0
        pair = day - 2
        if pair < 0 or pair >= len(self.gi.group_ops.arc_maps):
            return 0.0
        return float(self.gi.group_ops.arc_maps[pair].get((prev_item, item), 0.0))

    def _day_scores(self, day):
        if day not in self._score_cache:
            k = day - self.today
            items, utils = self.pool_items[k], self.pool_utils[k]
            self._score_cache[day] = s5.base_scores_for_day(
                self.gi.base_model, items, utils, self.gi.popularity)
        return self._score_cache[day]

    def base_score(self, day, item):
        return float(self._day_scores(day)[item])

    def base_rank(self, day, item):
        if day not in self._rank_cache:
            k = day - self.today
            items = self.pool_items[k]
            scores = self._day_scores(day)
            ordered = sorted(items, key=lambda q: (-float(scores[q]), str(q)))
            self._rank_cache[day] = {q: r for r, q in enumerate(ordered)}
        return self._rank_cache[day][item] + 1     # 1-indexed, per adapter contract


# ==========================================================================
# extended per-group loop: vista, horizon_maxmin, rollout, sharing one
# irrecoverable-day probe.
# ==========================================================================

def run_group_extended(gi: GroupInstance, *, run_rollout=False, rollout_budget=None,
                       rollout_seed=None, rollout_aggregate="mean", max_rejects=200,
                       policies=None):
    """Faithful copy of s5_simulate.run_group()'s loop (lines 654-1215),
    restricted to policy in {"vista", "horizon_maxmin", "rollout"}. See
    module docstring for why this is a copy rather than a wrapper."""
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

    anchor_ceiling, anchor_robust = ceiling, ceiling_robust
    basis = anchor_ceiling if alpha_basis == "nominal" else anchor_robust
    alpha = s5.relative_service_level(max(basis, 1e-6), rho)
    alpha_enforced = alpha
    if robust_margin > 0.0:
        alpha_enforced = float(min(alpha + robust_margin, max(basis, 1e-6)))
    targets = alpha_enforced * references

    if policies is not None:
        policy_names = list(policies)
    else:
        policy_names = ["vista", "horizon_maxmin"] + (["rollout"] if run_rollout else [])

    records = []
    for name in policy_names:
        history = np.zeros(n)
        overrides = 0
        abstentions = 0
        base_loss = 0.0
        statuses: list[str] = []
        certified = 0
        runtimes: list[float] = []
        irrecoverable = None
        reach_margins: list[float] = []
        days_infeasible = 0
        days_solver_failed = 0
        picks: list[str] = []
        pool_items = [list(d) for d in day_items]
        pool_utils = [np.asarray(u, dtype=float) for u in utilities]
        consumed = 0.0
        previous = None
        budget_exhausted = 0
        operational_failure = 0
        rollouts_attempted = rollouts_failed = 0

        for t in range(horizon):
            day_ops = ops.with_state(consumed, t)
            if previous is not None and ops.enabled:
                keep_now, exhausted = day_ops.admissible(
                    previous, pool_items[0], remaining_legs=horizon - t - 1)
                if exhausted:
                    budget_exhausted += 1
                    operational_failure = 1
                    break
                if len(keep_now) < len(pool_items[0]):
                    idx = [pool_items[0].index(q) for q in keep_now]
                    pool_items[0] = keep_now
                    pool_utils[0] = pool_utils[0][idx]

            disc_utils = pool_utils   # gamma == 1.0
            scores = s5.base_scores_for_day(base_model, pool_items[0], disc_utils[0], popularity)
            problem = s5.build_problem(members, pool_items, disc_utils, history,
                                       targets, scores, slack, day_ops, version=t,
                                       predecessor=previous, visited=picks)

            reachable, reach_status = s5.attainability_ceiling(
                members, pool_items, disc_utils, history, references, reach_slack, day_ops)
            if reachable is None:
                if reach_status == "INFEASIBLE":
                    days_infeasible += 1
                else:
                    days_solver_failed += 1
            else:
                reach_margins.append(float(reachable - alpha))
            lost = reachable is None and reach_status == "INFEASIBLE"
            if irrecoverable is None and (lost or (reachable is not None
                                                   and reachable < alpha - 1e-9)):
                irrecoverable = t + 1
            ranks, top = deterministic_base_ranks(problem)

            if name == "vista":
                result = select_vista(problem, s5.CONFIG)
                statuses.append(result.decision_status)
                certified += int(result.decision_status in ("PASS_THROUGH", "OVERRIDE"))
                if result.selected_item is None:
                    abstentions += 1
                choice = result.selected_item if result.selected_item is not None else top
                overrides += int(bool(result.intervention))

            elif name == "horizon_maxmin":
                outcome = maximize_common_coverage(problem, s5.CONFIG, cap_at_one=False)
                statuses.append("HORIZON_MAXMIN")
                choice = outcome.selected_item if outcome.selected_item is not None else top
                overrides += int(choice != top)

            else:  # rollout
                budget_left = ops.total_budget - consumed if ops.enabled and ops.total_budget else float("inf")
                adapter = _SamplingAdapter(gi, t + 1, pool_items, disc_utils, budget_left)
                rng = __import__("random").Random(
                    (rollout_seed or 0) * 1_000_003 + t + hash(gi.group_id) % 99991)
                rhr = RecedingHorizonRollout(adapter, rollout_budget, rng, max_rejects,
                                            rollout_aggregate)
                credit = {m: float(history[i]) for i, m in enumerate(members)}
                visited_set = set(picks)
                item, diag = rhr.select(t + 1, previous, visited_set, budget_left, credit)
                rollouts_attempted += rhr.rollouts_attempted
                rollouts_failed += rhr.rollouts_failed
                if item is None:
                    budget_exhausted += 1
                    operational_failure = 1
                    break
                choice = item
                statuses.append(diag["status"])
                overrides += diag["override"]

            base_loss += float(scores[top]) - float(scores[choice])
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

        record = {
            "policy": name,
            "alpha": alpha,
            "total_utility": float(history.sum()),
            "override_rate": overrides / horizon,
            "abstention_rate": abstentions / horizon,
            "base_score_loss": base_loss,
            "irrecoverable_day": irrecoverable if irrecoverable else 0,
            "irrecoverable": int(irrecoverable is not None or operational_failure),
            "irrec_merit": int(irrecoverable is not None and not operational_failure),
            "irrec_ops": int(operational_failure),
            "days_infeasible": days_infeasible,
            "days_solver_failed": days_solver_failed,
            "days_budget_exhausted": budget_exhausted,
            "operational_failure": operational_failure,
            "reach_margin_min": float(np.min(reach_margins)) if reach_margins else float("nan"),
            "picks": "|".join(picks),
            "member_utilities": "|".join(f"{v:.6f}" for v in history),
        }
        if name == "rollout":
            record["rollouts_attempted"] = rollouts_attempted
            record["rollouts_failed"] = rollouts_failed
            record["decision_ms_placeholder"] = 0.0
        records.append(record)

    return records, {"ceiling": ceiling, "ceiling_robust": ceiling_robust, "alpha": alpha}


def load_evaluation_groups(city):
    """Adapter-shaped entry point rollout_policy.py expects. NOT used
    for the actual run (run_group_extended() above supplies real InstanceAdapter
    semantics inline, day by day) -- provided so `python3 rollout_policy.py`
    fails informatively rather than silently if invoked directly instead of
    through run_rollout_comparator.py."""
    raise NotImplementedError(
        "rollout_policy.py's own driver (run_group()) does not have "
        "per-day state to compute a real terminal_irrecoverable(). Use "
        "run_rollout_comparator.py, which calls run_group_extended() in this "
        "file instead -- it shares the exact per-day irrecoverability probe "
        "with the vista/horizon_maxmin branches rather than approximating it "
        "from a terminal credit vector."
    )
