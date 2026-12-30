# Specification of the two supplementary runs (written 2026-12-28, before any of them was run)

Common setting: Google Local, the 480 user-disjoint groups per city, same pools, seeds, graph, budget,
rho = 0.90, Delta = 0, sigma = 0 (the confirmatory margin), policies base / MICA / horizon control.
Every configuration below is reported for both cities whatever it shows.

Known beforehand: an earlier Yelp run (2026-12-05) used a rating-scale
MF model as the utility. The base failed on 0/110 and 0/109 trips and MICA never intervened.

## A. Learned predictor family (replaces eq. 13 entirely, no category term)
Training: training split only (to 2017-12-31), users with >= 5 reviews (roster members always kept),
items with >= 10. Hyperparameters chosen on the last 10% of the training split by date.
 A1 biased matrix factorisation, rating scale: u = (clip(r,1,5)-1)/4.
 A2 the same model, min-max scaled per member over the city's 400-item catalogue.
 A3 BPR matrix factorisation (visits as positives), min-max scaled per member over the same catalogue.
Predictive quality on the test split: pairwise ordering accuracy of stars (metric of Supplementary S10)
and AUC of visited against unvisited catalogue items; both also for eq. (13).
Within-group Kendall correlation of the utilities is reported next to the failure rate.

## B. MICA on top of LT-Prop (utility)
r(q) = rank of item q under the LT-Prop (utility) score at the current state (gamma = 1, tie = 0.1).
Policies: LT-Prop alone, MICA with that ranking, horizon control (overrides counted against that ranking).
Gate: LT-Prop alone should reproduce 45/480 and 48/480 failures of Table 3 (up to tie-breaking).

## C. Margin check
Google Local at sigma = 0.416 with the base ranking of the paper; Yelp at the margin obtained when
category profiles are built for every calibration user instead of roster members only.
