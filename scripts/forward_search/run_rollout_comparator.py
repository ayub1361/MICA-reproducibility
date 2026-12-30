#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the rollout comparator (Supplementary S10) for one city.
Settings: rollout_protocol.md. Run validate_rollout_harness.py first.
"""
import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from forward_search_simulator import iter_confirmatory_groups, run_group_extended  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    ap.add_argument("--budgets", default="20,100,500")
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--aggregate", default="mean", choices=["mean"])
    ap.add_argument("--max-rejects", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    budgets = [int(b) for b in args.budgets.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]

    groups = list(iter_confirmatory_groups(args.city))
    print(f"{args.city}: {len(groups)} canonical evaluation groups loaded")

    rows = []
    for R in budgets:
        for seed in seeds:
            t_start = time.perf_counter()
            per_group = []
            for gi in groups:
                records, meta = run_group_extended(
                    gi, rollout_budget=R, rollout_seed=seed,
                    rollout_aggregate=args.aggregate, max_rejects=args.max_rejects,
                    policies=["rollout"])
                if meta.get("skipped"):
                    continue
                rec = {r["policy"]: r for r in records}["rollout"]
                per_group.append(rec)

            ok = [g for g in per_group if not g["operational_failure"]]
            if not ok:
                print(f"{args.city} R={R} seed={seed}: no usable groups, skipping row")
                continue
            row = {
                "city": args.city, "aggregate": args.aggregate, "budget": R, "seed": seed,
                "n_groups": len(ok),
                "irrecoverability": sum(g["irrecoverable"] for g in ok) / len(ok),
                "intervention_rate": statistics.fmean(g["override_rate"] for g in ok),
                "base_score_loss": statistics.fmean(g["base_score_loss"] for g in ok),
                "median_decision_ms": 0.0,
                "rollout_failure_rate": (
                    sum(g["rollouts_failed"] for g in ok)
                    / max(sum(g["rollouts_attempted"] for g in ok), 1)),
            }
            rows.append(row)
            elapsed = time.perf_counter() - t_start
            print("%-12s agg=%-4s R=%-4d seed=%d  n=%d  irrec=%.4f  interv=%.4f  "
                 "rollout_fail=%.3f  (%.1fs)"
                 % (args.city, args.aggregate, R, seed, len(ok),
                    row["irrecoverability"], row["intervention_rate"],
                    row["rollout_failure_rate"], elapsed), flush=True)

    if not rows:
        sys.exit("no rows produced")
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nwrote %s  (%d rows)" % (args.out, len(rows)))


if __name__ == "__main__":
    main()
