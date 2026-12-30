"""Mean within-group Kendall tau of modelled member utilities over the city POI set."""
import sys, json, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import kendalltau
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mica.exp_utilities import build_utility_matrix, category_matrix, content_profiles
pdir, mdir, tag, city, split = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
from mica.s5_simulate import _stable_hash
slug = city.lower()
g = pd.read_parquet(pdir/'cities'/f'groups_{slug}_{tag}_n3.parquet')
pois = pd.read_parquet(pdir/'cities'/f'pois_{slug}_{tag}.parquet')
train = pd.read_parquet(pdir/f'reviews_train_{tag}.parquet')
ub = pd.read_parquet(mdir/f'user_bias_{tag}.parquet').set_index('user_id')['user_bias'] if (mdir/f'user_bias_{tag}.parquet').exists() else pd.Series(dtype=float)
ib = pd.read_parquet(mdir/f'item_bias_{tag}.parquet').set_index('business_id')['item_bias']
gm = json.loads((mdir/f'predictor_meta_{tag}.json').read_text())['global_mean']
mem = set(u for r in g.members for u in r)
cats = category_matrix(pois); iv, uv = content_profiles(train, cats, mem)
taus=[]
for _, r in g.iterrows():
    if split=='eval' and _stable_hash(str(r.group_id))%2==0: continue
    if r.family=='adversarial': continue
    M = build_utility_matrix(list(r.members), pois, gm, ub, ib, iv, uv, 0.5)
    M = np.asarray(M); M = M if M.shape[0]==len(r.members) else M.T
    taus.append(np.mean([kendalltau(M[a],M[b])[0] for a,b in itertools.combinations(range(M.shape[0]),2)]))
print(city, tag, split, len(taus), round(float(np.mean(taus)),3))
