#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Check of the forward-search simulator against the main simulator.

For every evaluation group of both cities, `mica.s5_simulate.run_group()` and
`forward_search_simulator.run_group_extended()` must agree exactly on
irrecoverability, the day of the loss, the override rate, the base-score loss,
and the total utility of MICA and the horizon control. The city-level rates are
then compared with those of Table S5. The script exits with an error on any
mismatch.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("MICA_POLICIES", "vista,horizon_maxmin")  # skip the other policies of the field

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from forward_search_simulator import iter_confirmatory_groups, run_group_extended, PROJECT_SRC  # noqa: E402

sys.path.insert(0, str(PROJECT_SRC))
from mica import s5_simulate as s5   # noqa: E402

FIELDS = ["irrecoverable", "irrecoverable_day", "override_rate", "base_score_loss",
         "total_utility"]

# City-level rates of Table S5.
# Per-group agreement alone does not rule out a stale canon list or a config
# drift that shifts every group the same way -- this is the check that would
# catch that.
EXPECT = {
    "Philadelphia": {"n": 110,
                     "vista":          (0.0000, 0.0432),
                     "horizon_maxmin": (0.0000, 0.2705)},
    "Tampa":        {"n": 109,
                     "vista":          (0.0000, 0.0642),
                     "horizon_maxmin": (0.0000, 0.3693)},
}
TOL = 5e-4


def real_run_group_records(gi):
    records, _meta = s5.run_group(
        gi.members, gi.day_items, gi.utilities, gi.references, 0.90, gi.slack,
        gi.popularity, 42,  # per-group seed is irrelevant to vista/horizon_maxmin
        gi.base_model, gi.alpha_basis, gi.group_ops, 1.0,
        gi.reach_slack, {"gdro_stepsize": 0.01, "cvar_alpha": 0.2}, None,
        "full", gi.robust_margin, gamma=gi.gamma, category_of=None,
    )
    return {r["policy"]: r for r in records if r["policy"] in ("vista", "horizon_maxmin")}


def main():
    total_mismatches = 0
    for city in ("Philadelphia", "Tampa"):
        print("=" * 74)
        print(f"CITY: {city}")
        print("=" * 74)
        n_groups = 0
        agg = {"vista": {"irrec": 0, "interv_num": 0, "interv_den": 0},
              "horizon_maxmin": {"irrec": 0, "interv_num": 0, "interv_den": 0}}

        for gi in iter_confirmatory_groups(city):
            n_groups += 1
            real = real_run_group_records(gi)
            mine_records, _ = run_group_extended(gi, run_rollout=False)
            mine = {r["policy"]: r for r in mine_records}

            for pol in ("vista", "horizon_maxmin"):
                r, m = real[pol], mine[pol]
                for f in FIELDS:
                    rv, mv = r[f], m[f]
                    if rv is None or mv is None:
                        ok = (rv is None and mv is None)
                    elif isinstance(rv, (int, np.integer)):
                        ok = (rv == mv)
                    else:
                        rv_f, mv_f = float(rv), float(mv)
                        ok = abs(rv_f - mv_f) < 1e-9 or (np.isnan(rv_f) and np.isnan(mv_f))
                    if not ok:
                        total_mismatches += 1
                        print(f"  MISMATCH group={gi.group_id} policy={pol} field={f} "
                              f"real={rv!r} mine={mv!r}")
                agg[pol]["irrec"] += r["irrecoverable"]
                agg[pol]["interv_num"] += round(r["override_rate"] * 4)
                agg[pol]["interv_den"] += 4

            if n_groups % 10 == 0:
                print(f"  ...{n_groups} groups checked so far", flush=True)

        print(f"  groups checked: {n_groups}")
        exp = EXPECT[city]
        if n_groups != exp["n"]:
            total_mismatches += 1
            print(f"  AGGREGATE MISMATCH {city}: n_groups={n_groups} expected {exp['n']}")
        for pol in ("vista", "horizon_maxmin"):
            irrec_rate = agg[pol]["irrec"] / n_groups
            interv_rate = agg[pol]["interv_num"] / agg[pol]["interv_den"]
            e_irr, e_int = exp[pol]
            flag = ""
            if abs(irrec_rate - e_irr) > TOL or abs(interv_rate - e_int) > TOL:
                total_mismatches += 1
                flag = "  <-- AGGREGATE MISMATCH"
                print(f"  AGGREGATE MISMATCH {city}/{pol}: irrec={irrec_rate:.4f} "
                      f"(exp {e_irr:.4f})  interv={interv_rate:.4f} (exp {e_int:.4f})")
            print(f"  {pol:<16} irrec={irrec_rate:.4f}  interv={interv_rate:.4f}{flag}")

    print()
    if total_mismatches:
        print(f"{total_mismatches} mismatch(es).")
        sys.exit(1)
    print("All evaluation groups agree.")


if __name__ == "__main__":
    main()
