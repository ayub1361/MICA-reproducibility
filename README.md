# MICA: reproducibility material

Code, run commands and result tables for the paper

> A. Zeinvand-Lorestani, M. Mohammadrezaei, and M. Kolahkaj, "Preventing irrecoverable fairness loss in sequential group recommendation: A minimal-intervention filter with attainability guarantees," submitted to *World Wide Web*.

MICA (Minimal Intervention for Contract Attainability) is a filter that runs on top of an arbitrary base group recommender. Before each daily commitment it solves a day-layered mixed-integer program (P) to check whether every member's entitlement is still attainable over the remaining horizon. It keeps the base recommender's choice when the contract stays attainable and otherwise commits the highest-ranked feasible alternative. In raw simulator output the MICA policy is labelled `vista`.

## Contents

| Folder | What it holds |
|---|---|
| `src/mica/` | The method, the 29 compared policies, the day-by-day simulator (`mica.s5_simulate`) and the data pipeline. |
| `scripts/experiments/` | Shell scripts that build the processed Yelp and Google Local corpora, the utility models, city catalogs and calibration. |
| `scripts/studies/` | Harness of the studies added for this paper (`study_sim.py`), the user-disjoint group builder, and the exact command line of every run in `scripts/studies/jobs/`. |
| `scripts/learned_predictor/` | Learned utility predictors (matrix factorization and BPR), their quality measures, the check of the calibration profiles, and the exact runs of Tables S8 (LT-Prop rows), S9 margins, and S11. |
| `scripts/forward_search/` | Receding-horizon rollout and Monte Carlo tree search comparators (Supplementary S10), with their pre-specified protocols. |
| `scripts/analysis/` | Recomputation of Table 3 (with Holm correction) and of the Yelp field from the per-group outcomes; bootstrap intervals of the intervention ratio. |
| `scripts/figures/` | `make_figures.py` draws Figs. 1 to 5 and Fig. S1 at their printed size. |
| `results/main/` | One CSV per results table of the paper (Tables 2 to 7), plus the per-group outcomes of the confirmatory Google Local run. |
| `results/supplementary/` | One CSV per table of the Supplementary Material (Tables S2 to S14), plus the per-group outcomes of the Yelp evaluation run. |
| `results/forward_search/` | Rollout and MCTS results (per seed and aggregated). |
| `results/figure_data/` | The numbers plotted in each figure. |
| `tests/` | Unit tests, including an exact brute-force check of the MILP on small instances. |

## Where each table and figure comes from

| Paper item | Result file | Produced by |
|---|---|---|
| Table 2, decision instances and protocol | `results/main/table2_instances_and_protocol.csv` | data pipeline, calibration files |
| Table 3, confirmatory results (Google Local) | `results/main/table3_confirmatory_google_local.csv`; per-group outcomes of all 29 policies on 480 groups per city in `results/main/table3_per_group_outcomes_google_local.csv` | `scripts/studies/jobs/jobs_batch2.txt`; `scripts/analysis/table3_statistics.py` |
| Table 4, replications on Yelp | `results/main/table4_replications_yelp.csv` | `scripts/experiments/run_*.sh`, `scripts/studies/jobs/jobs_batch2.txt` (user-disjoint rows) |
| Table 5, revealed availability | `results/main/table5_revealed_availability.csv` | Yelp: `scripts/studies/jobs/jobs_batch1.txt` (`B_dyn*`), `jobs_batch3.txt` (`R_rob*`), `jobs_now*.txt` (`O_off*`, whole-trip plan); Google Local: `jobs_ga.txt`, `jobs_ga2.txt` |
| Table 6, cost across group size and contract level | `results/main/table6_cost_group_size_and_contract.csv` | Yelp: `scripts/studies/jobs/jobs_batch3.txt` (`V_*`); Google Local: `jobs_batch4.txt`, `jobs_g5redo.txt`, `jobs_g6.txt` (`G5/*`) |
| Table 7, scale study | `results/main/table7_scale.csv` | `scripts/studies/jobs/jobs_batch3.txt` (`S_*` runs) |
| Table S2, counterexample of Proposition 1 | `results/supplementary/tableS2_proposition1_counterexample.csv` | (analytical) |
| Table S3, study design | `results/supplementary/tableS3_study_design.csv` | (design table) |
| Table S4, component ablation | `results/supplementary/tableS4_component_ablation.csv` | `mica.s5_simulate --ablate` |
| Table S5, full field on Yelp | `results/supplementary/tableS5_full_field_yelp.csv`; per-group outcomes in `tableS5_per_group_outcomes_yelp.csv` | `scripts/experiments/run_confirmatory.sh`; `scripts/analysis/tableS5_statistics_yelp.py` |
| Table S6, dependence on the margin σ | `results/supplementary/tableS6_margin_dependence.csv` | `mica.s5_simulate --slack` |
| Table S7, paired comparison (Yelp) | `results/supplementary/tableS7_paired_comparison_yelp.csv` | per-group outcomes |
| Table S8, four design dimensions | `results/supplementary/tableS8_design_dimensions.csv` | `mica.s5_simulate` at σ = 0.41582 |
| Table S9, history-dependent utility | `results/supplementary/tableS9_history_dependent_utility.csv` | `mica.s5_simulate --gamma` |
| Table S10, history-dependent utility at the confirmatory margins | `results/supplementary/tableS10_history_dependent_confirmatory_margin.csv` | `scripts/studies/jobs/jobs_batch4.txt` (`mica.s5_simulate --gamma`) |
| Table S11, learned utility predictors | `results/supplementary/tableS11_learned_predictors.csv`; per-group outcomes of these runs in `results/supplementary/per_group_learned_and_margin_runs.csv`, summary in `summary_learned_and_margin_runs.csv` | `scripts/learned_predictor/` |
| Table S12, full field (Google Local) | `results/supplementary/tableS12_full_field_google_local.csv` | as Table 3 |
| Table S13, tightened target under revealed availability | `results/supplementary/tableS13_tightened_target_revealed_availability.csv` | `scripts/studies/jobs/jobs_batch1.txt` (`study_sim.py --deltas --unavail`) |
| Table S14, misspecified unavailability rate | `results/supplementary/tableS14_misspecified_unavailability_rate.csv` | `scripts/studies/jobs/jobs_ms.txt` (`study_sim.py --policies mica_rob --unavail p --rob-p p_hat`) |
| Fig. 1 | `results/figure_data/fig1_trajectory.csv` | `scripts/figures/make_figures.py` |
| Fig. 2 | (architecture diagram) | `scripts/figures/make_figures.py` |
| Fig. 3 | `results/figure_data/fig3_day_of_loss.csv` (Google Local) | `scripts/figures/make_figures.py` |
| Fig. 4 | `results/figure_data/fig4_policy_field.csv` (Google Local) | `scripts/figures/make_figures.py` |
| Fig. 5 | `results/figure_data/fig5_cost_and_scope.csv` | `scripts/figures/make_figures.py` |
| Fig. S1 | `results/figure_data/figS1_contract_level.csv` | `scripts/figures/make_figures.py` |

The table CSVs reproduce the printed tables. In the per-group files, member identifiers are replaced by salted hashes, which keeps the membership structure (used by the cluster bootstrap on Yelp) without redistributing user identifiers.

## Installation

Python 3.13 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick checks without the datasets

```bash
PYTHONPATH=src:. python -m unittest discover -s tests -t .
python scripts/analysis/table3_statistics.py
python scripts/analysis/mica_ratio_ci.py --csv results/main/table3_per_group_outcomes_google_local.csv \
       --numerator "horizon max-min control" --denominator MICA
python scripts/analysis/tableS5_statistics_yelp.py
python scripts/figures/make_figures.py
```

`table3_statistics.py` recomputes every column of Table 3 from the per-group file: irrecoverability with Wilson intervals, contract attainment, worst-member coverage, intervention rate, base-score loss, and exact McNemar p-values against MICA with Holm correction over the 27 policies that fail on at least one trip.

## Rerunning the experiments

The datasets are not redistributed. Download them from their providers and accept their terms:

- Yelp Open Dataset, January 2022 release: https://business.yelp.com/data/resources/open-dataset/ . Place the JSON files in `data/raw/`.
- Google Local Reviews (Pennsylvania and Florida review and metadata files). Place them in `data/raw/dataset2/`.

From the repository root:

```bash
export PYTHONPATH=src
bash scripts/experiments/prepare_data.sh                 # Yelp: corpus, split, utility model, catalogs, groups, calibration -> data/processed, models
bash scripts/experiments/run_replication_google_local.sh # Google Local: corpus, split, utility model, catalogs -> data/processed/google, models_google_pre_pandemic

# user-disjoint Google Local rosters (Section 5.2): 120 seed users per family for three members, 60 for four and five
mkdir -p data/processed/google_dj/cities
cp data/processed/google/reviews_*_google_pre_pandemic.parquet data/processed/google_dj/
cp data/processed/google/cities/pois_*_google_pre_pandemic.parquet data/processed/google_dj/cities/
for CITY in Philadelphia Tampa; do
  python scripts/studies/build_disjoint_groups.py --processed-dir data/processed/google --out-dir data/processed/google_dj/cities \
         --tag google_pre_pandemic --city $CITY --size 3 --groups-per-family 120
  for N in 4 5; do
    python scripts/studies/build_disjoint_groups.py --processed-dir data/processed/google --out-dir data/processed/google_dj/cities \
           --tag google_pre_pandemic --city $CITY --size $N --groups-per-family 60
  done
done
# user-disjoint Yelp rosters (Table 4): the same builder runs out of unassigned users at 124 (Philadelphia) and 81 (Tampa) groups
mkdir -p data/processed/yelp_dj/cities
cp data/processed/reviews_*_pre_pandemic.parquet data/processed/yelp_dj/
cp data/processed/cities/*_pre_pandemic.parquet data/processed/yelp_dj/cities/
for CITY in Philadelphia Tampa; do
  python scripts/studies/build_disjoint_groups.py --processed-dir data/processed --out-dir data/processed/yelp_dj/cities \
         --tag pre_pandemic --city $CITY --size 3
done

# every run of the paper, four in parallel
mkdir -p runs/logs runs/G5 runs/GA runs/MS runs/C_google_disjoint runs/D_yelp_disjoint runs/G_gamma
bash scripts/studies/run_queue.sh scripts/studies/jobs/jobs_batch2.txt b2 4   # Table 3, Table S12, Figs. 3-4, user-disjoint Yelp rows
bash scripts/studies/run_queue.sh scripts/studies/jobs/jobs_batch1.txt b1 4   # Yelp revealed availability, tightened targets, myopic filter, whole-trip plan
bash scripts/studies/run_queue.sh scripts/studies/jobs/jobs_batch3.txt b3 4   # Yelp group size, contract level, scale, scenario-robust variant
bash scripts/studies/run_queue.sh scripts/studies/jobs/jobs_ga.txt ga 3       # Google Local revealed availability
```

The learned-predictor study, the runs of MICA above LT-Prop, and the larger-margin runs of Section 6.1 are described in `scripts/learned_predictor/README.md`.

The remaining job files (`jobs_batch4.txt`, `jobs_g5redo.txt`, `jobs_g6.txt`, `jobs_ga2.txt`, `jobs_now*.txt`, `jobs_ms.txt`) hold the other runs reported in Tables 5, 6, S10 and S14, one command per line; `jobs_g5redo.txt` and `jobs_g6.txt` re-run some `jobs_batch4.txt` cells with less memory and give the same results.

The rollout and MCTS comparators use the Yelp evaluation groups:

```bash
python scripts/forward_search/validate_rollout_harness.py     # must agree with the main simulator on every group
python scripts/forward_search/run_rollout_comparator.py --city Philadelphia --out rollout_philadelphia.csv
python scripts/forward_search/run_mcts_field.py Philadelphia  # writes mcts_philadelphia.csv
```

Their settings were fixed before any result was inspected (`rollout_protocol.md` and `mcts_protocol.md` in the same folder).

Each simulator run writes one row per group and policy, together with a provenance file that records the configuration and input hashes. The program (P) is solved with the HiGHS solver bundled with SciPy (relative MIP gap 0, time limit 30 s). The runs added for this paper were executed on a virtual machine with four Intel Xeon cores at 2.10 GHz and 15 GB of memory, with up to four runs in parallel; decision times depend on the machine. Where several anchors are exactly tied, the solver may return a different but equivalent choice, which can move individual cells of the ablation table slightly.

## License

The code is released under the MIT License (see `LICENSE`). The datasets remain subject to their providers' terms.
