# Do the neighbors delivering a PPR score help rank temporal links?

[Paper reproduction table](REPRODUCTION.md) · [Download aggregate results](https://github.com/xiaobri/Link-prediction/releases/tag/round15-ppr) · [Offline interactive chart](https://github.com/xiaobri/Link-prediction/releases/download/round15-ppr/effects.html)

This experiment freezes the structural and temporal scorers and asks how much
their validation-fitted combination benefits from decomposing the last PPR
step. See the [analysis plan](PLAN.md) and [results in Chinese](../ROUND15.md).
The implementation follows the time-decay settings in [Fei et al., Table 5](https://arxiv.org/pdf/2610.38385#page=15).
All graphs use strict history before each timestamp. This changes the refresh
frequency for GoogleLocal, Yelp, Taobao and tgbl-coin. No leaderboard claim
follows from those comparisons.

## Inputs

For the original Time-decay PPR scores on the three full panels, use the
[standalone CPU instructions](../round13/PPR.md), including the GoogleLocal
batch diagnostic. The learned extension below has additional requirements.

Run from the code root on Linux. Use the pinned TGB and TGB-Seq checkouts,
dependencies, native extensions and external `LP_ROOT` from the
[environment instructions](../round12/README.md), plus SciPy 1.15.3.
The main and first six extension graphs reuse existing results. Use
single-graph Sum8 throughout, including tgbl-review, tgbl-coin and tgbl-flight.
Use the exact original splits, weights, evaluation panels and round 13 ranks.

* [Main inputs](VALIDATION.md) and [six sampled panels](EXTRA_INPUTS.md)
  list the earlier data dependencies. Follow [round 13](../round13/README.md)
  to build them. Also run the [round 13 PPR commands](../round13/PPR.md)
  for the three complete and three sampled TGB-Seq panels.
  Keep both Base and Sum8 weights and ranks for each of the three full
  panels. After PPR scoring, generate the stored equal mixtures checked
  by the main test loop. Skip this step if the same files already exist.

  ```bash
  for graph in Flickr YouTube GoogleLocal; do
      python -m round13.combine "$graph"
  done
  ```
* [Five smaller streams](SMALL.md) require additional raw files. Their
  candidate sets are generated locally. Sum8 training runs on each graph
  separately with seeds 0 through 4. The small-graph replay uses the same
  history feature code, with exact millisecond groups on Reddit.
* Use a C++17 compiler with OpenMP and an x86-64 build with extended
  long-double exponents. The [long propagation](LONG.md) CUDA implementation
  targets the RTX A6000 with nvcc and SM 8.6. The other 12 graphs use CPU
  propagation. Torch also uses CUDA for fitting and branch prediction.
  The [age calculation](AGE.md) is a control inspired by EAGLE.

## Commands

The driver below runs stages sequentially on one visible GPU. For parallel
execution, run individual per-graph commands from [run.sh](run.sh) in
separate processes with their own CUDA_VISIBLE_DEVICES. Keep the same
output directories and wait for both groups before reporting. Rerunning
a stage rewrites the corresponding round 15 artifacts.

```bash
set -euo pipefail
export PYTHON="${PYTHON:-python3}" CUDA_VISIBLE_DEVICES=0
export THREADS=16 OMP_THREAD_LIMIT=16 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
LP_TEST_CUDA=1 ./run_tests.sh
./round15/run.sh main
./round15/run.sh extension
./round15/run.sh report
# Also requires the separate round13.ppr --batch-check GoogleLocal run.
"$PYTHON" -m round15.paper_results
```

Use the original, frozen results to rerun only the report and comparison steps if all
round 15 predictions and reciprocal ranks already exist. The driver reads
data from the external root. The original tests and paper do not need the
new experiment outputs.

## Scoring and validation

[flow.cpp](flow.cpp) reuses the sparse history cursor and exact partial
propagations from round 13. [long.cu](long.cu) evaluates strict per-query
prefixes on the two long propagation tasks. Both implementations output
float64 triples of score, maximum contribution and sum of squares, grouping
parallel contributions by delivering node before computing either statistic.
The source restart remains fixed. [audit.py](audit.py) and
[extra_audit.py](extra_audit.py) check moment bounds for every candidate,
then compare independent historical snapshots. Each branch and correction
uses midranks with all duplicate positions. The test loop checks against the
TGB evaluator on TGB and the TGB-Seq evaluator on other lists of width 101.

[correction.py](correction.py) selects the temporal weight from 51 uniform
grid points by validation MRR, resolving ties toward smaller weights.
It fits each nested correction by minimizing the mean listwise negative
log likelihood plus 0.0005 times squared coefficient norm. A uniform
training objective and zero initialization are used throughout.
The 13 controls contain both log scores and probabilities, log equal
mixture, a nonzero PPR flag, both relative margins, disagreement, endpoint
age and their selected interactions. Margin adds the protected gap and
its product with disagreement. Flow further adds remaining and diversity
fractions and both products. [counts.py](counts.py) adds three historical
counts and the corresponding products to either the controls or Flow.
No selected coefficient varies by candidate position or node identity.

The first three graphs use 16,384 validation lists apiece. Additional
graphs use 4,096 validation and 4,096 test lists apiece. Each graph and
training seed gets a separate fit. The fixed-mixture choice and correction
both use that same validation sample. Tests never choose the coefficients.
A zero listwise PPR mass falls back to the temporal branch in mixtures.
The raw PPR comparator still assigns a tie to all positions.

## Files and uncertainty

The stage directories are `$LP_ROOT/runs/round15/<graph>` for the three
full panels and `$LP_ROOT/runs/round15-extra/<graph>` for other panels.
For each split, `*_flow.npy`, `*_age.npy`, `*_counts.npy` and
`*_logits_<seed>.npy` share row and candidate order. For each seed,
`fit_<seed>.json` and `counts_fit_<seed>.json` give the fitted coefficients.
`test_rr_<seed>.npy` and `counts_rr_<seed>.npy` follow the arm order in
[report.py](report.py). All model scores rank candidate positions, with
the observed destination in column zero only for fitting and evaluation.

The report writes `main.json`, `extension.json`, their CSV equivalents,
`diagnostics.json` and the offline interactive chart `effects.html` to
`$LP_ROOT/runs/round15`. Estimates first average events within a seed and
then seeds within a graph. The two panels are summarized separately with
equal graph weights. The bootstrap resamples five seeds and the observed
time blocks independently with replacement within each graph. All arms use
the same draws. Times are rounded to the nearest day relative to the first
evaluated query, except for six-hour bins on tgbl-coin. Intervals use the
2.5th and 97.5th percentiles of 10,000 paired draws. They condition on the
sampled queries, validation fits and graphs. They do not model new graphs
or account for multiple comparisons. The estimate excluding Taobao and
[restart and rounding diagnostics](diagnostics.py) are post hoc checks.
