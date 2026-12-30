"""Per-user pairwise ordering accuracy on a held-out split (ties in truth skipped),
averaged over users with >=2 distinct ratings; same metric as Supplementary S10."""
import sys, numpy as np, pandas as pd
def pacc(df, col):
    accs = []
    for _, g in df.groupby("user_id"):
        if len(g) < 2 or g.stars.nunique() < 2: continue
        s = g.stars.to_numpy(); p = g[col].to_numpy()
        i, j = np.triu_indices(len(s), 1); m = s[i] != s[j]
        if m.sum() == 0: continue
        ok = np.sign(p[i][m] - p[j][m]) == np.sign(s[i][m] - s[j][m]); tie = p[i][m] == p[j][m]
        accs.append((ok.sum() + 0.5 * tie.sum()) / m.sum())
    return float(np.mean(accs)), len(accs)
npz, heldout = sys.argv[1], sys.argv[2]
z = np.load(npz, allow_pickle=True)
ho = pd.read_parquet(heldout, columns=["user_id", "business_id", "stars"])
uix = pd.Series(np.arange(len(z["users"])), index=z["users"]); iix = pd.Series(np.arange(len(z["items"])), index=z["items"])
ho = ho[ho.user_id.isin(uix.index) & ho.business_id.isin(iix.index)]
u = uix[ho.user_id].to_numpy(); i = iix[ho.business_id].to_numpy()
ho = ho.assign(bias=z["mu"] + z["bu"][u] + z["bi"][i], mf=z["mu"] + z["bu"][u] + z["bi"][i] + (z["P"][u] * z["Q"][i]).sum(1))
ho = ho.sample(frac=1, random_state=0).groupby("user_id").head(30)
print(npz, "bias-only", pacc(ho, "bias"), "MF", pacc(ho, "mf"))
