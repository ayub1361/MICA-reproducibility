# Learned utility predictors, other base recommenders, larger margins

Run from the repository root after `prepare_data.sh`, `run_replication_google_local.sh`, and `build_disjoint_groups.py`.

```bash
mkdir -p work/learned_predictor runs/W runs/logs
python scripts/learned_predictor/prepare_ratings.py
gcc -O3 -march=native -ffast-math -o work/learned_predictor/fact scripts/learned_predictor/factorize.c -lm
cd work/learned_predictor
./fact mf 16 0.01 0.1 20 1.0 mf.bin        # settings chosen on the last 10% of the training split
./fact bpr 32 0.1 0.005 60 1.0 bpr.bin
cd ../..
python scripts/learned_predictor/build_utilities.py
bash scripts/studies/run_queue.sh scripts/studies/jobs/jobs_learned_and_margins.txt lm 4
python scripts/learned_predictor/calibration_profiles_check.py   # margin and signed error with profiles for all calibration users (Yelp)
```

`PROTOCOL.md` is the protocol written before the simulation runs. A1: biased matrix factorization on the rating scale; A2: the same scores rescaled per member; A3: BPR scores rescaled per member. `LTP`: MICA above the daily ranking of LT-Prop (utility). `C416` and `YP`: the confirmatory setting at larger margins.
