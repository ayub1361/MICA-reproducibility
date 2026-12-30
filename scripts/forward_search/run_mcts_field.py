#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the tree-search comparator for one city: budgets 20, 100, 500 and five
seeds (mcts_protocol.md). Run validate_rollout_harness.py first.

Usage: python scripts/forward_search/run_mcts_field.py Philadelphia
"""
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from mica_mcts import run_group_mcts_multi  # noqa: E402
from forward_search_simulator import iter_confirmatory_groups  # noqa: E402

CITY = sys.argv[1] if len(sys.argv) > 1 else "Philadelphia"
BUDGETS = [20, 100, 500]
SEEDS = [1, 2, 3, 4, 5]

rows = []
n_groups = 0
t_start = time.perf_counter()
for gi in iter_confirmatory_groups(CITY):
    n_groups += 1
    recs, meta = run_group_mcts_multi(gi, budgets=BUDGETS, seeds=SEEDS)
    if meta.get("skipped"):
        print(f"  group {gi.group_id} skipped: {meta['reason']}")
        continue
    rows.extend(recs)
    if n_groups % 10 == 0:
        elapsed = time.perf_counter() - t_start
        print(f"  {CITY}: {n_groups} groups, {elapsed:.0f}s elapsed", flush=True)

df = pd.DataFrame(rows)
raw_out = Path(f"mcts_{CITY.lower()}_raw.csv")
df.to_csv(raw_out, index=False)
print(f"wrote {raw_out} ({len(df)} rows, {n_groups} groups)")

# aggregate: vista/horizon_maxmin once, mcts per (budget, seed) then median over seeds
agg_rows = []
for pol in ("vista", "horizon_maxmin"):
    sub = df[df.policy == pol]
    n = len(sub)
    agg_rows.append(dict(city=CITY, policy=pol, budget=None, n_groups=n,
                         irrecoverability=round(sub["irrecoverable"].mean(), 4),
                         intervention_rate=round(sub["override_rate"].mean(), 4),
                         median_decision_ms=round(sub["median_decision_ms"].median(), 4)))

mcts = df[df.policy == "mcts"]
for budget in BUDGETS:
    per_seed = []
    for seed in SEEDS:
        s = mcts[(mcts.budget == budget) & (mcts.seed == seed)]
        per_seed.append(dict(
            irrec=s["irrecoverable"].mean(), interv=s["override_rate"].mean(),
            ms=s["median_decision_ms"].median()))
    seed_df = pd.DataFrame(per_seed)
    agg_rows.append(dict(
        city=CITY, policy="mcts", budget=budget, n_groups=len(mcts[mcts.budget == budget]) // len(SEEDS),
        irrecoverability=round(float(seed_df["irrec"].median()), 4),
        irrecoverability_min=round(float(seed_df["irrec"].min()), 4),
        irrecoverability_max=round(float(seed_df["irrec"].max()), 4),
        intervention_rate=round(float(seed_df["interv"].median()), 4),
        median_decision_ms=round(float(seed_df["ms"].median()), 4),
    ))

out = pd.DataFrame(agg_rows)
agg_out = Path(f"mcts_{CITY.lower()}.csv")
out.to_csv(agg_out, index=False)
print(out.to_string(index=False))
print(f"wrote {agg_out}")
