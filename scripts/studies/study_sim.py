"""Harness of the additional studies: focused re-simulation of MICA and its horizon-informed
comparators, with three extensions that the original simulator does not have.

  * offline whole-trip optimiser (plan once on day 1, execute open loop)
  * dynamic availability (forecast pools known on day 1; on each day a random
    fraction of the forecast items is unavailable, revealed only that day)
  * independent evaluator (outcomes re-scored with a second utility model)
  * per-decision wall-clock times (P50/P95/P99/max) and MILP-call counts

The instance construction (roster, eval split, shared RNG stream for daily pools,
utility matrix, references, alpha) is copied from mica.s5_simulate so that the
static base / MICA / horizon-control rows reproduce that simulator group by group
(validation gate, see validate_against_s5.py)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import milp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mica.entitlements import prepare_entitlements  # noqa: E402
from mica.exp_utilities import build_utility_matrix, category_matrix, content_profiles  # noqa: E402
from mica.milp import _build_model, _decode, choose_minimum_base_rank, maximize_common_coverage, solve_model, verify_witness  # noqa: E402
from mica.models import SolverConfig  # noqa: E402
from mica.policy import deterministic_base_ranks, select_vista  # noqa: E402
from mica.profile import relative_service_level  # noqa: E402
from mica.s5_simulate import (OpsSettings, _resolve_offset_path, _stable_hash,  # noqa: E402
                              attainability_ceiling, attainability_ceiling_witness,
                              base_scores_for_day, build_problem, make_scenario,
                              sample_days)
from mica.scenario_ops import CityGeometry  # noqa: E402

CONFIG = SolverConfig(time_limit_seconds=30.0, compute_selected_gamma=False)


# --------------------------------------------------------------------------- policies
def ranks_for(items, scores):
    ordered = sorted(items, key=lambda q: (-float(scores[q]), str(q)))
    return {q: r for r, q in enumerate(ordered)}, ordered[0]


def ltprop_scores(items, utility_block, history, tie_breaking=0.1):
    """Per-item score of the long-term proportionality rule, utility variant (gamma = 1),
    as in mica.osf_baselines.LongTermProportionality, so that its daily ranking can serve
    as the base ranking r(q) of MICA. Rounded to 12 decimals, the tolerance of the rule."""
    day = np.asarray(utility_block, float).T
    n = day.shape[0]
    total = float(np.clip(history, 0.0, None).sum())
    totals = np.maximum(total, total + day.sum(axis=0))
    remainder = totals[None, :] / n - np.asarray(history, float)[:, None]
    gain = np.where(day >= 0.0, np.maximum(0.0, np.minimum(day, remainder)), np.minimum(0.0, day - remainder))
    over = remainder <= day
    gain[over] += tie_breaking * (day[over] - remainder[over])
    return {q: round(float(v), 12) for q, v in zip(items, gain.sum(axis=0))}


def offline_plan(problem, layer_scores, objective="rank"):
    """Whole-trip plan on the declared (forecast) instance, solved once on day 1:
    minimise the summed displacement from the base recommender over all remaining
    days subject to C1-C5 at the contract level. On day s >= 2 the base choice
    depends on the previous anchor (only arcs of the operational graph are
    admissible), so the displacement of anchor b reached from a is charged on the
    transition variable z_{a,b}: its rank among a's successors ("rank") or an
    indicator that it is not a's best successor ("dev")."""
    r0, _ = deterministic_base_ranks(problem)
    idx, c, integ, bounds, cons = _build_model(
        problem, objective="min_rank", config=CONFIG, lambda_lower=1.0,
        lambda_upper=1.0, base_ranks=r0)
    scen = problem.scenarios[0]
    for q, rr in r0.items():
        c[idx.current[q]] = float(rr) if objective == "rank" else float(rr > 0)
    for day in range(1, scen.horizon):
        for q in scen.day_items[day]:
            c[idx.action(0, day, q)] = 0.0
        succ = {}
        for (s_i, d_i, a_, b_), col in idx.transitions.items():
            if s_i == 0 and d_i == day - 1:
                succ.setdefault(a_, []).append((b_, col))
        for a_, lst in succ.items():
            order = sorted(lst, key=lambda bc: (-float(layer_scores[day][bc[0]]), str(bc[0])))
            for rnk, (b_, col) in enumerate(order):
                c[col] = float(rnk) if objective == "rank" else float(rnk > 0)
    res = milp(c=c, integrality=integ, bounds=bounds, constraints=cons,
               options={"time_limit": 60.0, "mip_rel_gap": 0.0, "disp": False})
    if res.x is None:
        return None, "INFEASIBLE"
    _, witness = _decode(problem, idx, np.asarray(res.x, float))
    return tuple(witness[0]), "OPTIMAL" if res.status == 0 else f"STATUS{res.status}"


def mica_one_call(problem):
    """Fast path: solve the second stage (11) at the contract level directly.
    If it is feasible, its answer is the MICA decision (the base top is chosen
    whenever it admits a contract continuation); otherwise fall back to the full
    two-stage procedure. Returns (item, n_milp_calls)."""
    ranks, top = deterministic_base_ranks(problem)
    s2 = choose_minimum_base_rank(problem, CONFIG, required_coverage=1.0, base_ranks=ranks)
    if s2.has_incumbent and s2.verification is not None and s2.verification.valid \
            and s2.verification.min_coverage >= 1.0 - CONFIG.certificate_tolerance:
        return s2.selected_item, 1
    r = select_vista(problem, CONFIG)
    return (r.selected_item if r.selected_item is not None else top), 3


def mica_score(problem, scores):
    """MICA variant whose second stage minimises base-score loss instead of rank."""
    ranks, top = deterministic_base_ranks(problem)
    gaps = {q: float(scores[top]) - float(scores[q]) for q in problem.current_items}
    s2 = choose_minimum_base_rank(problem, CONFIG, required_coverage=1.0, base_ranks=gaps)
    if s2.has_incumbent and s2.verification is not None and s2.verification.valid \
            and s2.verification.min_coverage >= 1.0 - CONFIG.certificate_tolerance:
        return s2.selected_item
    r = select_vista(problem, CONFIG)
    return r.selected_item if r.selected_item is not None else top


# --------------------------------------------------------------------------- one trajectory
def simulate(name, *, members, fc_items, fc_utils, avail, references, targets, alpha,
             slack, ops, base_model, popularity, horizon, eval_utils=None,
             offline=None, rob_S=8, rob_p=0.2, rob_seed=0):
    """Run one policy over one group. fc_items/fc_utils: forecast layers (lists);
    avail[t]: set of items actually available on day t (== forecast in the static
    setting). Irrecoverability is measured ex post on the realised pools."""
    n = len(members)
    history = np.zeros(n)
    pool_items = [list(d) for d in fc_items]
    pool_utils = [np.asarray(u, float) for u in fc_utils]
    previous, consumed, picks = None, 0.0, []
    overrides, base_loss, irrec_day, opfail = 0, 0.0, None, 0
    times, calls = [], 0
    offline_hits = 0
    for t in range(horizon):
        day_ops = ops.with_state(consumed, t)
        # today's realised layer
        keep_idx = [j for j, q in enumerate(pool_items[0]) if q in avail[t]]
        today = [pool_items[0][j] for j in keep_idx]
        today_u = pool_utils[0][keep_idx]
        if previous is not None and ops.enabled:
            adm, exhausted = day_ops.admissible(previous, today, remaining_legs=horizon - t - 1)
            if exhausted or not adm:
                opfail = 1
                break
            j2 = [today.index(q) for q in adm]
            today, today_u = adm, today_u[j2]
        if not today:
            opfail = 1
            break
        plan_items = [today] + pool_items[1:]
        plan_utils = [today_u] + pool_utils[1:]
        # realised future (oracle) for the irrecoverability measurement
        real_items = [today]
        real_utils = [today_u]
        for k in range(1, len(pool_items)):
            jj = [j for j, q in enumerate(pool_items[k]) if q in avail[t + k]]
            real_items.append([pool_items[k][j] for j in jj])
            real_utils.append(pool_utils[k][jj])
        reach, status = attainability_ceiling(members, real_items, real_utils, history,
                                              references, slack, day_ops)
        lost = (reach is None and status == "INFEASIBLE") or (reach is not None and reach < alpha - 1e-9)
        if irrec_day is None and lost:
            irrec_day = t + 1
        if base_model == "ltprop_u":
            scores = ltprop_scores(today, today_u, history)
        else:
            scores = base_scores_for_day(base_model, today, today_u, popularity)
        problem = build_problem(members, plan_items, plan_utils, history, targets, scores,
                                slack, day_ops, version=t, predecessor=previous, visited=picks)
        ranks, top = deterministic_base_ranks(problem)
        t0 = time.perf_counter()
        if name == "base":
            choice = top
        elif name == "mica":
            r = select_vista(problem, CONFIG); calls += 2
            choice = r.selected_item if r.selected_item is not None else top
        elif name.startswith("mica_delta"):
            # targets already tightened by the caller
            r = select_vista(problem, CONFIG); calls += 2
            choice = r.selected_item if r.selected_item is not None else top
        elif name == "mica_fast":
            choice, k = mica_one_call(problem); calls += k
        elif name == "mica_score":
            choice = mica_score(problem, scores); calls += 2
        elif name == "mica_myopic":
            pp = build_problem(members, plan_items[:1], plan_utils[:1], history, targets, scores,
                               slack, day_ops, version=t, predecessor=previous, visited=picks)
            r = select_vista(pp, CONFIG); calls += 2
            choice = r.selected_item if r.selected_item is not None else top
        elif name.startswith("mica_rob"):
            from mica.models import RouteScenario, DecisionProblem
            prng = np.random.default_rng([rob_seed, t, len(picks)])
            scens = []
            for j in range(rob_S):
                it_j, ut_j = [plan_items[0]], [plan_utils[0]]
                for k in range(1, len(plan_items)):
                    keep = prng.random(len(plan_items[k])) >= rob_p
                    if not keep.any():
                        keep[prng.integers(len(keep))] = True
                    it_j.append([q for q, kk in zip(plan_items[k], keep) if kk])
                    ut_j.append(plan_utils[k][keep])
                base_s = make_scenario(members, it_j, ut_j, day_ops)
                scens.append(RouteScenario(scenario_id=f"s{j}", member_ids=base_s.member_ids,
                                           day_items=base_s.day_items, utilities=base_s.utilities,
                                           item_costs=base_s.item_costs, transition_costs=base_s.transition_costs,
                                           budget=base_s.budget))
            rp = DecisionProblem(problem_id="rob", scenarios=tuple(scens), credited_history=problem.credited_history,
                                 entitlements=problem.entitlements, base_scores=problem.base_scores,
                                 predecessor=problem.predecessor, visited=problem.visited,
                                 incoming_arcs=problem.incoming_arcs, state_version=t,
                                 coverage_slack=problem.coverage_slack)
            r = select_vista(rp, CONFIG); calls += 2
            if not r.target_reachable:   # no action certified in every sampled scenario: certify on the forecast
                r = select_vista(problem, CONFIG); calls += 2
            choice = r.selected_item if r.selected_item is not None else top
        elif name == "control":
            o = maximize_common_coverage(problem, CONFIG, cap_at_one=False); calls += 1
            choice = o.selected_item if o.selected_item is not None else top
        elif name in ("offline", "offline_dev"):
            planned = offline[t] if offline is not None and t < len(offline) else None
            if planned in today:
                choice = planned; offline_hits += 1
            else:
                choice = top          # open-loop plan broken: repair with the base choice
        else:
            raise ValueError(name)
        times.append((time.perf_counter() - t0) * 1000.0)
        overrides += int(choice != top)
        base_loss += float(scores[top]) - float(scores[choice])
        if previous is not None and ops.enabled and ops.geometry is not None:
            consumed += ops.geometry.distance_km(previous, choice)
        previous = choice
        jsel = today.index(choice)
        history = history + today_u[jsel]
        picks.append(str(choice))
        nxt_i, nxt_u = [], []
        for li, lu in zip(pool_items[1:], pool_utils[1:]):
            kk = [j for j, q in enumerate(li) if q != choice]
            nxt_i.append([li[j] for j in kk]); nxt_u.append(lu[kk])
        pool_items, pool_utils = nxt_i, nxt_u
    cov_t = (history - slack) / np.where(targets <= 0, 1e-9, targets)
    contract_met = int((not opfail) and len(picks) == horizon and cov_t.min() >= 1 - 1e-9)
    return {
        "policy": name, "irrecoverable": int(irrec_day is not None or opfail),
        "irrec_day": irrec_day or 0, "op_failure": opfail, "contract_met": contract_met,
        "n_decisions": len(picks), "n_overrides": overrides,
        "override_rate": overrides / horizon, "base_score_loss": base_loss,
        "worst_cov": float((history / references).min()),
        "picks": "|".join(picks), "times_ms": "|".join(f"{x:.3f}" for x in times),
        "milp_calls": calls, "offline_hits": offline_hits,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--city", required=True)
    p.add_argument("--tag", default="pre_pandemic")
    p.add_argument("--processed-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--members", type=int, default=3)
    p.add_argument("--horizon", type=int, default=4)
    p.add_argument("--pool-size", type=int, default=20)
    p.add_argument("--rho", type=float, default=0.9)
    p.add_argument("--blend", type=float, default=0.5)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--budget-mult", type=float, default=1.5)
    p.add_argument("--slack", type=float, default=-1.0, help="<0: calibration file")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split", choices=["all", "eval", "calib"], default="eval")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--policies", default="base,mica,control")
    p.add_argument("--unavail", type=float, default=0.0,
                   help="fraction of each future forecast pool that turns out unavailable")
    p.add_argument("--unavail-seed", type=int, default=2026)
    p.add_argument("--rob-S", type=int, default=8)
    p.add_argument("--rob-p", type=float, default=-1.0, help="assumed unavailability; <0 = --unavail")
    p.add_argument("--deltas", default="", help="comma list of Delta values for mica_delta")
    p.add_argument("--utility", choices=["blend", "mf", "learned"], default="blend",
                   help="utility model used for planning AND outcome measurement")
    p.add_argument("--eval-mf", type=Path, default=None,
                   help="MF model dir: also re-score each trajectory under MF (independent evaluator)")
    p.add_argument("--mf-dir", type=Path, default=None)
    p.add_argument("--base-model", choices=["utilitarian", "least_misery", "popularity", "ltprop_u"],
                   default="utilitarian", help="recommender whose daily ranking r(q) MICA filters")
    p.add_argument("--learned", type=Path, default=None,
                   help="npz with users, items, U (users x items utilities in [0,1]); used with --utility learned")
    p.add_argument("--shard", default="0/1", help="i/n: simulate every n-th group only")
    a = p.parse_args()
    shard_i, shard_n = map(int, a.shard.split("/"))
    learned = None
    if a.utility == "learned":
        z = np.load(a.learned, allow_pickle=True)
        learned = ({u: j for j, u in enumerate(z["users"])}, {q: j for j, q in enumerate(z["items"])}, z["U"])

    slug = a.city.lower().replace(" ", "_")
    cdir = a.processed_dir / "cities"
    groups = pd.read_parquet(cdir / f"groups_{slug}_{a.tag}_n{a.members}.parquet")
    pois = pd.read_parquet(cdir / f"pois_{slug}_{a.tag}.parquet")
    # memory: only reviews of this city's candidate points are used (profiles and popularity)
    train = pd.read_parquet(a.processed_dir / f"reviews_train_{a.tag}.parquet", columns=["user_id", "business_id"],
                            filters=[("business_id", "in", list(map(str, pois["business_id"])))])
    ub = pd.read_parquet(a.model_dir / f"user_bias_{a.tag}.parquet").set_index("user_id")["user_bias"]
    ib = pd.read_parquet(a.model_dir / f"item_bias_{a.tag}.parquet").set_index("business_id")["item_bias"]
    gm = json.loads((a.model_dir / f"predictor_meta_{a.tag}.json").read_text())["global_mean"]
    if a.slack < 0:
        slack = float(json.loads(_resolve_offset_path(a.model_dir, a.tag, slug, a.members, a.horizon)
                                 .read_text())["trajectory_offset_total"])
    else:
        slack = a.slack
    geometry = CityGeometry.from_frame(pois)
    ops = OpsSettings(geometry, enabled=True, k_nearest=a.k, max_km=None,
                      budget_multiplier=a.budget_mult)
    members_all = set(u for row in groups["members"] for u in row)
    cats = category_matrix(pois)
    item_vectors, user_vectors = content_profiles(train, cats, members_all)
    counts = train["business_id"].value_counts()
    pop = pois["business_id"].map(counts).fillna(0.0)
    pop = (pop - pop.min()) / max(1e-9, float(pop.max() - pop.min()))
    popularity = dict(zip(pois["business_id"], pop.astype(float)))
    poi_ids = pois["business_id"].to_numpy()
    mf = None
    mf_dir = a.mf_dir or a.eval_mf
    if mf_dir is not None:
        mf = load_mf(mf_dir, a.tag)

    rng = np.random.default_rng(a.seed)
    frame = groups if a.limit <= 0 else groups.head(a.limit)
    in_split = {str(g): (a.split == "all") or ((_stable_hash(str(g)) % 2 == 0) == (a.split == "calib"))
                for g in frame["group_id"]}
    pols = [x for x in a.policies.split(",") if x]
    deltas = [float(x) for x in a.deltas.split(",") if x]
    rows = []
    t_start = time.time()
    for counter, (_, row) in enumerate(frame.iterrows(), start=1):
        members = list(row["members"])
        matrix = build_utility_matrix(members, pois, gm, ub, ib, item_vectors, user_vectors, a.blend)
        day_items, utilities = sample_days(rng, poi_ids, matrix, a.horizon, a.pool_size)
        if not in_split[str(row["group_id"])] or counter % shard_n != shard_i:
            continue
        if learned is not None:
            ui, qi, L = learned
            rows_u = [ui[m] for m in members]
            utilities = [np.asarray(L[np.ix_(rows_u, [qi[q] for q in d])], float).T for d in day_items]
        if a.utility == "mf":
            mfm = mf_matrix(mf, members, poi_ids)
            utilities = [mfm[:, [list(poi_ids).index(q) for q in d]].T for d in day_items]
        gops = ops.freeze([list(d) for d in day_items])
        scen = make_scenario(members, day_items, utilities, gops)
        try:
            ent = prepare_entitlements(scen, 1.0, config=CONFIG)
        except Exception as e:  # noqa: BLE001
            rows.append({"group_id": row["group_id"], "family": row["family"], "excluded": type(e).__name__})
            continue
        refs = np.asarray(ent.solo_attainable, float)
        if refs.min() <= 1e-9:
            rows.append({"group_id": row["group_id"], "family": row["family"], "excluded": "zero_ref"})
            continue
        ceil_r, _, _ = attainability_ceiling_witness(members, day_items, utilities, np.zeros(len(members)),
                                                     refs, slack, gops)
        if ceil_r is None:
            rows.append({"group_id": row["group_id"], "family": row["family"], "excluded": "robust_ceiling_infeasible"})
            continue
        alpha = relative_service_level(max(ceil_r, 1e-6), a.rho)
        targets = alpha * refs
        # availability realisation (independent stream keyed on the group id)
        if a.unavail > 0:
            arng = np.random.default_rng([a.unavail_seed, _stable_hash(str(row["group_id"])) % (2**32)])
            avail = []
            for t, d in enumerate(day_items):
                if t == 0:
                    avail.append(set(d))          # day-1 pool is observed when planning starts
                else:
                    drop = arng.random(len(d)) < a.unavail
                    avail.append({q for q, dd in zip(d, drop) if not dd})
        else:
            avail = [set(d) for d in day_items]
        # realised-instance contract feasibility (ex post)
        real_items = [[q for q in d if q in avail[t]] for t, d in enumerate(day_items)]
        real_utils = [np.asarray(utilities[t])[[d.index(q) for q in real_items[t]]] for t, d in enumerate(day_items)]
        ceil_real, _, _ = attainability_ceiling_witness(members, real_items, real_utils, np.zeros(len(members)),
                                                        refs, slack, gops)
        realised_feasible = int(ceil_real is not None and ceil_real >= alpha - 1e-9)
        common = dict(members=members, fc_items=day_items, fc_utils=utilities, avail=avail,
                      references=refs, alpha=alpha, slack=slack, ops=gops, base_model=a.base_model,
                      popularity=popularity, horizon=a.horizon)
        offline = offline_dev = None
        if "offline" in pols:
            lay_scores = [base_scores_for_day("utilitarian", d, u, popularity) for d, u in zip(day_items, utilities)]
            prob0 = build_problem(members, day_items, utilities, np.zeros(len(members)), targets,
                                  lay_scores[0], slack, gops.with_state(0.0, 0), version=0)
            t0 = time.perf_counter()
            offline, ostat = offline_plan(prob0, lay_scores)
            off_ms = (time.perf_counter() - t0) * 1000
        if "offline_dev" in pols:
            lay_scores = [base_scores_for_day("utilitarian", d, u, popularity) for d, u in zip(day_items, utilities)]
            prob0 = build_problem(members, day_items, utilities, np.zeros(len(members)), targets,
                                  lay_scores[0], slack, gops.with_state(0.0, 0), version=0)
            offline_dev, _ = offline_plan(prob0, lay_scores, objective="dev")
        for pol in pols:
            r = simulate(pol, targets=targets, offline=(offline_dev if pol == "offline_dev" else offline), rob_S=a.rob_S,
                         rob_p=(a.rob_p if a.rob_p >= 0 else a.unavail),
                         rob_seed=_stable_hash("rob" + str(row["group_id"])) % (2**32), **common)
            if pol == "offline":
                r["offline_plan_ms"] = off_ms
            rows.append({**r, "group_id": row["group_id"], "family": row["family"],
                         "alpha": alpha, "slack": slack, "realised_feasible": realised_feasible,
                         "members_ids": "|".join(members), "refs": "|".join(f"{v:.6f}" for v in refs)})
        for dl in deltas:
            tgt = min(alpha + dl, max(ceil_r, 1e-6)) * refs
            tag = dict(group_id=row["group_id"], family=row["family"], alpha=alpha, slack=slack,
                       realised_feasible=realised_feasible, members_ids="|".join(members),
                       refs="|".join(f"{v:.6f}" for v in refs))
            if "mica" in pols:
                r = simulate("mica_delta", targets=tgt, **common)
                r2 = rescore_declared(r, members, day_items, utilities, avail, refs, alpha, slack, gops, a.horizon)
                r2["policy"] = f"mica_delta{dl:g}"
                rows.append({**r2, **tag})
            for opol, oobj in (("offline", "rank"), ("offline_dev", "dev")):
                if opol not in pols:
                    continue
                lay_scores = [base_scores_for_day("utilitarian", d, u, popularity) for d, u in zip(day_items, utilities)]
                prob0d = build_problem(members, day_items, utilities, np.zeros(len(members)), tgt,
                                       lay_scores[0], slack, gops.with_state(0.0, 0), version=0)
                off_d, _ = offline_plan(prob0d, lay_scores, objective=oobj)
                r = simulate(opol, targets=tgt, offline=off_d, **common)
                r2 = rescore_declared(r, members, day_items, utilities, avail, refs, alpha, slack, gops, a.horizon)
                r2["policy"] = f"{opol}_delta{dl:g}"
                rows.append({**r2, **tag})
        if a.eval_mf is not None:
            add_mf_evaluation(rows, row, members, day_items, poi_ids, mf, gops, a)
        if counter % 20 == 0:
            print(f"{counter}/{len(frame)} groups, {time.time()-t_start:.0f}s", flush=True)
    out = pd.DataFrame(rows)
    out["city"] = a.city
    out["config"] = json.dumps({k: str(v) for k, v in vars(a).items()})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print("wrote", a.out, len(out))
    if "policy" in out:
        print(out.groupby("policy")[["irrecoverable", "contract_met", "override_rate", "base_score_loss"]].mean().round(4))


def rescore_declared(r, members, day_items, utilities, avail, refs, alpha, slack, ops, horizon):
    """Re-measure a mica_delta trajectory against the declared contract alpha."""
    picks = r["picks"].split("|") if r["picks"] else []
    history = np.zeros(len(members))
    pool_items = [list(d) for d in day_items]
    pool_utils = [np.asarray(u, float) for u in utilities]
    irrec = None
    consumed, prev = 0.0, None
    for t, q in enumerate(picks):
        day_ops = ops.with_state(consumed, t)
        real_items, real_utils = [], []
        for k in range(len(pool_items)):
            jj = [j for j, x in enumerate(pool_items[k]) if x in avail[t + k]]
            real_items.append([pool_items[k][j] for j in jj]); real_utils.append(pool_utils[k][jj])
        if prev is not None:
            adm, _ = day_ops.admissible(prev, real_items[0], remaining_legs=horizon - t - 1)
            j2 = [real_items[0].index(x) for x in adm]
            real_items[0], real_utils[0] = adm, real_utils[0][j2]
        reach, st = attainability_ceiling(members, real_items, real_utils, history, refs, slack, day_ops)
        if irrec is None and ((reach is None and st == "INFEASIBLE") or (reach is not None and reach < alpha - 1e-9)):
            irrec = t + 1
        j = pool_items[0].index(q)
        history = history + pool_utils[0][j]
        if prev is not None:
            consumed += ops.geometry.distance_km(prev, q)
        prev = q
        nxt_i, nxt_u = [], []
        for li, lu in zip(pool_items[1:], pool_utils[1:]):
            kk = [jx for jx, x in enumerate(li) if x != q]
            nxt_i.append([li[jx] for jx in kk]); nxt_u.append(lu[kk])
        pool_items, pool_utils = nxt_i, nxt_u
    r = dict(r)
    r["irrecoverable"] = int(irrec is not None or r["op_failure"])
    r["irrec_day"] = irrec or 0
    cov = (history - slack) / (alpha * refs)
    r["contract_met"] = int((not r["op_failure"]) and len(picks) == horizon and cov.min() >= 1 - 1e-9)
    return r


# --------------------------------------------------------------------------- MF utilities
def load_mf(d: Path, tag: str):
    z = np.load(d / f"mf_{tag}.npz", allow_pickle=True)
    return {"mu": float(z["mu"]), "bu": dict(zip(z["users"], z["bu"])), "bi": dict(zip(z["items"], z["bi"])),
            "P": dict(zip(z["users"], z["P"])), "Q": dict(zip(z["items"], z["Q"])), "k": z["P"].shape[1]}


def mf_matrix(mf, members, poi_ids):
    k = mf["k"]
    out = np.zeros((len(members), len(poi_ids)))
    Q = np.stack([mf["Q"].get(q, np.zeros(k)) for q in poi_ids])
    bi = np.array([mf["bi"].get(q, 0.0) for q in poi_ids])
    for i, u in enumerate(members):
        pu = mf["P"].get(u, np.zeros(k)); bu = mf["bu"].get(u, 0.0)
        r = mf["mu"] + bu + bi + Q @ pu
        out[i] = np.clip((np.clip(r, 1, 5) - 1) / 4.0, 0, 1)
    return out


def add_mf_evaluation(rows, row, members, day_items, poi_ids, mf, gops, a):
    """Independent evaluator: rescore each policy's realised itinerary of this group
    under MF utilities, with MF references and an MF contract (sigma = 0)."""
    mfm = mf_matrix(mf, members, poi_ids)
    pidx = {q: j for j, q in enumerate(poi_ids)}
    vutils = [mfm[:, [pidx[q] for q in d]].T for d in day_items]
    scen = make_scenario(members, day_items, vutils, gops)
    try:
        ent = prepare_entitlements(scen, 1.0, config=CONFIG)
    except Exception:  # noqa: BLE001
        return
    vref = np.asarray(ent.solo_attainable, float)
    if vref.min() <= 1e-9:
        return
    vceil, _, _ = attainability_ceiling_witness(members, day_items, vutils, np.zeros(len(members)), vref, 0.0, gops)
    if vceil is None:
        return
    valpha = relative_service_level(max(vceil, 1e-6), a.rho)
    for r in [x for x in rows if x.get("group_id") == row["group_id"] and "picks" in x and "eval_mf_cov" not in x]:
        picks = r["picks"].split("|") if isinstance(r["picks"], str) and r["picks"] else []
        h = np.zeros(len(members))
        for q in picks:
            h = h + mfm[:, pidx[q]]
        cov = h / vref
        r["eval_mf_cov_min"] = float(cov.min())
        r["eval_mf_alpha"] = valpha
        r["eval_mf_contract_met"] = int(len(picks) == a.horizon and cov.min() >= valpha - 1e-9)
        r["eval_mf_cov"] = 1


if __name__ == "__main__":
    main()
