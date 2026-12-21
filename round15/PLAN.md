# Round 15 · When should a temporal model correct diffusion?

Design recorded 2026-12-22 before fitting or inspecting new correction
results. This is exploratory work on three previously used benchmarks.
The test differences between PPR, Sum8, their equal mixture, and the
simple top-mass switch are already known. No external preregistration.

## Fixed experiment

* Use Flickr, YouTube and GoogleLocal. Freeze the original single-graph
  Sum8 fits (seeds 0–4) and the Fei et al. Table 5 PPR configurations.
  Every model uses strict pre-timestamp history, including GoogleLocal.
  Keep every official test list and every duplicate position. Compute
  official midrank reciprocal rank on the original negative positions.
* Per graph use 16,384 sorted, uniformly sampled validation events without
  replacement, seed 1501. Regenerate validation negatives with the TGB-Seq
  sampler on the entire validation stream before subsampling (seed 0).
  Neither branch is refit. Fit the small correction and choose mixing
  weights using this validation sample only, separately per frozen seed.
* Instrument only the final PPR propagation. Group contributions by
  distinct delivering neighbor, summing repeated interactions first.
  Record the raw score, largest contribution and sum of squared
  contributions. The restart at the source is an immutable offset.
  Check every test score and rank against round 13, plus independent
  matrix calculations. At the original transition probabilities, a lead
  larger than the leader's largest contribution protects a unique top
  rank under removal of any one delivering neighbor's final-hop mass.
  This is a sufficient test. It says nothing about correctness or full
  graph deletion and recomputation.
* Report PPR, Sum8, equal mixture, and best validation mixture on the
  grid 0, .02, ..., 1 of temporal weights. Use the same grid to rescale
  the temporal odds of an EAGLE-inspired endpoint-age baseline. Show its
  unscaled version as well. This is a matched-branch comparison, not a
  reproduction of the full EAGLE architecture. Include the known
  half-mass switch and a switch protecting certified PPR winners.
* Main method: a validation-fitted, regularized listwise correction of
  the fixed-mixture log score. First calibrate using only the two branch
  scores, relative margins and endpoint age. Add the remaining fraction
  after removing the largest contribution, diversity of delivering
  neighbors, the protected margin and their interactions with branch
  disagreement. Compare nested models under the same optimization,
  with no test-based choice of variants, rules or thresholds.
  Use a fixed quadratic coefficient of 0.001 on the mean negative log
  likelihood, and no per-position or node identifiers. Also measure a
  reduced model with only the protected margin added to calibration.
* Primary contrast is the complete correction minus its matched
  calibration without neighbor contributions, measured by graph and
  averaged equally over graphs. Also require evidence against fixed
  mixing, either branch alone, endpoint age and equal mixing. Use
  10,000 paired seed/time-block resamples for sensitivity within each
  graph. Report seed means and failures. Stratify by the observable
  certificate, never by the positive label for selecting an action.

## Decision

Before extending to additional graphs require positive full-minus-
calibration means on at least two of three graphs and a positive equal-
graph average, plus a positive average over validation-tuned fixed mixing.
If progress is weak, do not claim generalization or replace the compression
paper. Any later diagnostic after inspecting results will be labeled.

## Additional specificity check

After seeing initial validation fits, check whether cheap historical
counts explain the extra value of neighbor contributions. Add six
controls to calibration: destination distinct inbound and outbound
degree (log1p), scaled number of supporting records, and each of their
interactions with branch disagreement. The first comparison has exactly
as many coefficients as the flow model. Also measure the gain of
adding the flow features on top of all six controls. These extra
comparisons do not replace the primary analysis or select a new model.

## Expansion after the three-graph check

All three primary graph means improved over the matched calibration and
validation-weighted mixture. Freeze the same fits, feature sets, regularizer,
and grid for the other 11 streams. The six additional graphs in the existing
project use their original single-graph Sum8 fits. Preserve sample negatives,
duplicate positions and all strictly earlier events. Use the previous 4,096
event test sample on Yelp, Taobao and WikiLink (seed 1307), with the matching
validation procedure from stage one reduced to 4,096 rows. Draw 4,096 events
from each original TGB validation/test split (1501/1307), mapping repeated
triples back to official lists. Use seed 1501/1502 for up to 4,096 events in
each validation/test split on the five smaller graphs. These may require
local rather than released candidate generation and fresh Sum8 fits.
The extension is a sample-based robustness study with graph-specific
calibration. Report it separately from the original three full panels.

The six extra count terms are a secondary contrast. In particular, measure
the gain of all flow terms over calibration plus counts. Do not assign
improvement over PPR alone to the last-hop mechanism. Treat ties and
degenerate one-hop diffusion as valid outcomes. Keep datasets with losses.
