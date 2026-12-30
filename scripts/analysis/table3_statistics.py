"""Recompute Table 3 (confirmatory results on the user-disjoint Google Local groups) from the per-group outcomes:
irrecoverability with Wilson intervals, contract attainment, worst-member coverage, intervention rate,
base-score loss, and exact McNemar p-values against MICA with Holm correction over the policies that fail
on at least one trip (27 per city)."""
import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest


def wilson(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, c - h), min(1.0, c + h)


SHOWN = {"MICA": "MICA", "Horizon control": "horizon max-min control", "Weighted deficit": "weighted-deficit",
         "LT-Prop, utility": "LT-Prop (utility)", "Unfiltered base": "utilitarian (unfiltered base)"}


def main():
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=root / "results" / "main" / "table3_per_group_outcomes_google_local.csv")
    d = pd.read_csv(ap.parse_args().csv)
    rows = []
    for city, sub in d.groupby("city", sort=False):
        mica = sub[sub.policy == "MICA"].set_index("group_id").irrecoverable
        raw = {}
        for pol, s in sub.groupby("policy"):
            if pol == "MICA":
                continue
            a = s.set_index("group_id").irrecoverable.reindex(mica.index)
            n01, n10 = int(((a == 1) & (mica == 0)).sum()), int(((a == 0) & (mica == 1)).sum())
            if n01 + n10:
                raw[pol] = binomtest(n01, n01 + n10, 0.5).pvalue
        order = sorted(raw, key=raw.get)
        holm, run = {}, 0.0
        for j, pol in enumerate(order):
            run = max(run, min(1.0, (len(order) - j) * raw[pol]))
            holm[pol] = run
        for label, name in SHOWN.items():
            s = sub[sub.policy == name]
            n, k = len(s), int(s.irrecoverable.sum())
            lo, hi = wilson(k, n)
            rows.append(dict(city=city, policy=label, n=n, irrecoverability=round(k / n, 3), wilson_low=round(lo, 3),
                             wilson_high=round(hi, 3), contract=round(s.contract_met.mean(), 3),
                             worst_member_coverage=round(s.worst_member_coverage.mean(), 3),
                             intervention=round(s.n_overrides.sum() / s.n_decisions.sum(), 3),
                             base_loss=round(s.base_score_loss.mean(), 3),
                             p_holm=(f"{holm[name]:.2e}" if name in holm else "")))
        print(f"{city}: Holm family size = {len(order)}")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
