"""User-disjoint synthetic group roster (Section 5.2).

Same four family definitions as mica.group_builder (homogeneous, heterogeneous,
outlier, random) plus the adversarial family, but every user appears in at most
one group of the roster: seeds and partners are drawn only from users not yet
used. Groups are therefore independent units for inference (each user's data
enters one group only)."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mica.group_builder import signature, taste_vectors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--processed-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--city", required=True)
    p.add_argument("--size", type=int, default=3)
    p.add_argument("--groups-per-family", type=int, default=120)
    p.add_argument("--min-city-reviews", type=int, default=3)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--families", default="homogeneous,heterogeneous,outlier,random")
    a = p.parse_args()
    slug = a.city.lower().replace(" ", "_")
    cdir = a.processed_dir / "cities"
    pois = pd.read_parquet(cdir / f"pois_{slug}_{a.tag}.parquet")
    poi_ids = set(pois["business_id"])
    train = pd.read_parquet(a.processed_dir / f"reviews_train_{a.tag}.parquet")
    test = pd.read_parquet(a.processed_dir / f"reviews_test_{a.tag}.parquet")
    active = test.loc[test["business_id"].isin(poi_ids)]
    counts = active.groupby("user_id").size()
    candidates = counts[counts >= a.min_city_reviews].index
    profiles = taste_vectors(train.loc[train["business_id"].isin(poi_ids)], pois, candidates)
    profiles = profiles.loc[profiles.index.isin(candidates)]
    # drop users with an all-zero profile (no category signal)
    profiles = profiles.loc[np.linalg.norm(profiles.to_numpy(), axis=1) > 0]
    print(f"{a.city}: {len(candidates):,} candidates, {len(profiles):,} with profile")
    M = profiles.to_numpy(); ids = profiles.index.to_numpy()
    rng = np.random.default_rng(a.seed)
    used = np.zeros(len(ids), dtype=bool)
    fams = a.families.split(",")
    rec = []

    def pm(idx):
        s = M[idx] @ M[idx].T; iu = np.triu_indices(len(idx), 1); return float(s[iu].mean())

    def emit(f, idx):
        used[idx] = True
        mem = ids[idx]
        rec.append({"group_id": signature(mem), "family": f, "city": a.city,
                    "members": list(mem), "size": len(mem), "mean_pairwise_similarity": pm(idx)})

    for _ in range(a.groups_per_family):
        for f in fams:
            free = np.flatnonzero(~used)
            if len(free) < a.size:
                break
            s = int(rng.choice(free))
            others = free[free != s]
            sims = M[others] @ M[s]
            if f == "homogeneous":
                idx = np.concatenate([[s], others[np.argsort(-sims)[: a.size - 1]]])
            elif f == "heterogeneous":
                idx = np.concatenate([[s], others[np.argsort(sims)[: a.size - 1]]])
            elif f == "outlier":
                core = others[np.argsort(-sims)[: a.size - 2]]
                rest = others[~np.isin(others, core)]
                far = rest[np.argsort(M[rest] @ M[s])[:1]]
                idx = np.concatenate([[s], core, far])
            elif f == "random":
                idx = np.concatenate([[s], rng.choice(others, a.size - 1, replace=False)])
            elif f == "adversarial":
                sel = [s]
                for _k in range(a.size - 1):
                    pool = free[~np.isin(free, sel)]
                    worst = (M[pool] @ M[sel].T).max(axis=1)
                    sel.append(int(pool[np.argmin(worst)]))
                idx = np.array(sel)
            emit(f, idx)
    fr = pd.DataFrame(rec).drop_duplicates("group_id").reset_index(drop=True)
    allm = [u for m in fr.members for u in m]
    assert len(allm) == len(set(allm)), "roster is not user-disjoint"
    out = a.out_dir / "cities"; out.mkdir(parents=True, exist_ok=True)
    fr.to_parquet(out / f"groups_{slug}_{a.tag}_n{a.size}.parquet", index=False)
    print(f"{len(fr)} user-disjoint groups, {len(allm)} distinct users")
    print(fr.groupby("family")["mean_pairwise_similarity"].agg(["count", "mean", "std"]).round(3).to_string())

if __name__ == "__main__":
    main()
