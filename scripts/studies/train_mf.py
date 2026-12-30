"""Biased matrix factorisation (ALS, weighted-lambda) trained on the training split only.
Optional utility model of study_sim.py (--utility mf).
Reports held-out RMSE on the test split for MF and the bias-only predictor."""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp

p = argparse.ArgumentParser()
p.add_argument("--train", type=Path, required=True); p.add_argument("--test", type=Path, required=True)
p.add_argument("--out", type=Path, required=True); p.add_argument("--tag", required=True)
p.add_argument("--k", type=int, default=16); p.add_argument("--reg", type=float, default=0.08)
p.add_argument("--iters", type=int, default=12); p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
tr = pd.read_parquet(a.train, columns=["user_id", "business_id", "stars"])
te = pd.read_parquet(a.test, columns=["user_id", "business_id", "stars"])
mu = tr.stars.mean()
uc = tr.user_id.astype("category"); ic = tr.business_id.astype("category")
users = uc.cat.categories.to_numpy(); items = ic.cat.categories.to_numpy()
u = uc.cat.codes.to_numpy(); i = ic.cat.codes.to_numpy(); r = tr.stars.to_numpy(float)
nU, nI = len(users), len(items)
ni = np.bincount(i, minlength=nI); bi = np.bincount(i, r - mu, minlength=nI) / (ni + 25.0)
nu = np.bincount(u, minlength=nU); bu = np.bincount(u, r - mu - bi[i], minlength=nU) / (nu + 10.0)
e = r - mu - bu[u] - bi[i]
R = sp.csr_matrix((e, (u, i)), shape=(nU, nI)); Ind = sp.csr_matrix((np.ones_like(e), (u, i)), shape=(nU, nI))
RT, IndT = R.T.tocsr(), Ind.T.tocsr()
rng = np.random.default_rng(a.seed)
P = rng.normal(0, 0.05, (nU, a.k)); Q = rng.normal(0, 0.05, (nI, a.k))
def solve(Ind, R, F, n, reg):
    k = F.shape[1]; out = np.zeros((Ind.shape[0], k)); FF = np.einsum("ij,ik->ijk", F, F).reshape(len(F), k * k)
    B = R @ F
    for s in range(0, Ind.shape[0], 20000):
        G = (Ind[s:s+20000] @ FF).reshape(-1, k, k) + (reg * np.maximum(n[s:s+20000], 1))[:, None, None] * np.eye(k)
        out[s:s+20000] = np.linalg.solve(G, B[s:s+20000][:, :, None])[:, :, 0]
    return out
t0 = time.time()
uix = pd.Series(np.arange(nU), index=users); iix = pd.Series(np.arange(nI), index=items)
m = te.user_id.isin(uix.index) & te.business_id.isin(iix.index); tu = uix[te.user_id[m]].to_numpy(); ti = iix[te.business_id[m]].to_numpy(); tr_ = te.stars[m].to_numpy(float)
def rmse(pred): return float(np.sqrt(np.mean((np.clip(pred, 1, 5) - tr_) ** 2)))
base_rmse = rmse(mu + bu[tu] + bi[ti])
for it in range(a.iters):
    P = solve(Ind, R, Q, nu, a.reg); Q = solve(IndT, RT, P, ni, a.reg)
    print(f"iter {it+1}: test RMSE {rmse(mu + bu[tu] + bi[ti] + (P[tu]*Q[ti]).sum(1)):.4f}  ({time.time()-t0:.0f}s)", flush=True)
mf_rmse = rmse(mu + bu[tu] + bi[ti] + (P[tu] * Q[ti]).sum(1))
a.out.mkdir(parents=True, exist_ok=True)
np.savez(a.out / f"mf_{a.tag}.npz", mu=mu, users=users, items=items, bu=bu, bi=bi, P=P, Q=Q)
rep = {"tag": a.tag, "k": a.k, "reg": a.reg, "iters": a.iters, "n_train": int(len(tr)), "n_test_scored": int(m.sum()),
       "test_rmse_bias_only": base_rmse, "test_rmse_mf": mf_rmse}
(a.out / f"mf_{a.tag}_report.json").write_text(json.dumps(rep, indent=1)); print(rep)
