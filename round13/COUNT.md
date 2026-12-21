# Smoothed-Count under strict history

Plan fixed before these fits on 2026-12-21. Reimplement Qarkaxhija and Scholtes,
[arXiv:2609.35364](https://arxiv.org/pdf/2609.35364), §§4–5 and appendices G and I.
The paper and author publication page did not identify runnable public code.
This is a local reimplementation. The paper's Table 7 changes the test update
schedule for existing fits. Here training and validation also exclude the entire
current timestamp. All updates then follow raw file order, including within ties.

* Use the official TGB-Seq splits. Fit every training event with one fixed uniform
  negative per seed, excluding simultaneous positives for that source. Draw from
  the inclusive training destination ID range. The original plan used that
  same vocabulary for smoothing, with one correction below. For validation
  only, use the smaller of 32,768 and all validation
  queries, sampled uniformly without replacement, and 100 fixed negatives per
  query sampled with replacement under that same exclusion rule. This sample cap,
  random seeds and zero initialization are local choices. All events enter history.
* K=5, alpha=1, count time constant equal to the validation duration, recency
  scale 0.01 times the training duration. Use Appendix G Table 4 for features.
  Compare marginal and continuation backoff on validation, taking marginal in
  exact ties. Fit separate models for each graph. Optimize the sampled softmax
  with Adam (lr .01, betas .9/.999, epsilon 1e-8, no weight decay, gradient
  norm cap 1, shuffled batches of 256, at most 100 epochs). Bias cancels in
  pairwise differences and stays at zero. Stop at 10 epochs with no improvement
  in validation MRR. Keep each seed's first best epoch. Select one backoff by
  mean best validation MRR across five seeds (0–4). Freeze before testing.
* Score every official candidate in its original position, including duplicates.
  Verify midrank reciprocal ranks against TGB-Seq. Save one double precision
  array per seed in original test order, reporting means without ensembling.
  Initial graphs are Flickr and YouTube. Use the same rules for further TGB-Seq
  graphs if available. Previous rounds have already evaluated the social graphs.

### Vocabulary correction before WikiLink testing

The validation stream on WikiLink adds two destination IDs above the training
maximum of 1,300,997. Both were already known training nodes. We stopped the
first fit before selection and restarted with smoothing over the complete
training-plus-validation destination range (1 to 1,300,999). This avoids
omitting the two pseudocounts from the denominator. The implementation checks
that this range is contained in the union of training sources and destinations.
Only domain bounds and duration from validation set the fixed constants.
Test destinations do not determine the model or its vocabulary. The other
five graphs have identical training and training-plus-validation destination
ranges, and their original outputs store that common range as `training_vocab`.
Negative draws remain confined to training bounds on all graphs.

## Reproduction and checks

Use the round 12 environment. Run after the round 7 event and candidate panels
for the selected graphs are prepared (round 11 or 13 loaders). The build uses the
pybind11 headers shipped with PyTorch. Training and inference run entirely on CPU.
The initial run used g++ 9.4.0 and libstdc++. Other standard libraries may
implement uniform integer sampling and shuffles differently.

```bash
export PYTHONPATH="$LP_ROOT/vendor/TGB-Seq${PYTHONPATH:+:$PYTHONPATH}"
export OMP_THREAD_LIMIT=10 OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash round13/count_build.sh
python -m unittest discover -v -s tests -p 'test_round13_count*.py'
python -m round13.count Flickr YouTube GoogleLocal Yelp Taobao WikiLink
python -m round13.count_audit Flickr YouTube GoogleLocal Yelp Taobao WikiLink
```

The training and audit modules accept any one or more of the six graphs.
For new graphs one can start fitting once `events.npy` is complete by passing
`--wait-for-audit` to `round13.count`. The selection file is still written before
test scoring, which then waits up to one hour for `round13.data` to finish the
test audit. This was used for Yelp, Taobao and WikiLink.

OpenMP handles the read-only feature lookups within large timestamp groups.
The ten CPU fits (two backoffs times five seeds) run after replay, with
concurrency capped at the smaller of 10 and `OMP_THREAD_LIMIT`. The fitting
code caches the feature difference between the positive and the sampled
negative. It computes the binary softmax gradient directly. Feature vectors
use float32. Counts, gradients, Adam moments, scores and saved RR use float64.
Both backoff variants reuse the same negative draws and seed-specific shuffles.
A single fixed validation sample uses NumPy seed 13013. Training negative
streams and shuffles use MT19937 seeded by fit index 0–4. The validation
negative streams use MT19937 seeded by 31000 plus zero-based negative index.

The weight order is marginal log-probability, source conditional, five
transition conditionals (newest first), windowed co-occurrence, pair recency,
global recency, fast and slow pair recency. Unavailable positions are zero.
GoogleLocal and Taobao leave the last three features zero. Distinct
predecessors for the continuation base never decay. Every observed interaction
updates the co-occurrence counts once per position in the most recent five,
including repeated targets and earlier rows at the same timestamp. All queries
sharing a timestamp have already been scored before those updates.

Outputs live in `$LP_ROOT/runs/round13/count/<graph>/`. Files are replaced
when rerunning the same graph. `selection.json` records both backoffs, weights,
validation curves and the selected variant before test scoring starts.
`summary.json` adds test means, sample standard deviation and per-seed MRR.
`single_count_<seed>_test.npy` stores per-event RR. The audit checks the
selection and every saved rank's range, recomputes summary statistics, and
directly recounts the prefixes of the first, middle and final test events.
For those three lists, it compares all five ranks with independently evaluated
scores. The unit tests separately compare every feature to a dense recount
including tied timestamps, repeated events and contexts longer than five.

## Measured results

Strict replay in training, validation and test. Values are means and sample
standard deviations over five fits. Table 7 from the paper uses a different
training and selection schedule. Its entries are shown for context only.

| Graph | Training events | Test lists | Selected backoff | Local MRR | Paper Table 7 |
| --- | ---: | ---: | --- | ---: | ---: |
| Flickr | 5,738,138 | 609,679 | continuation | 0.545017 ± 0.000842 | 0.5497 |
| YouTube | 2,730,407 | 232,865 | marginal | 0.615363 ± 0.000217 | 0.6158 |
| GoogleLocal | 1,802,833 | 43,546 | continuation | 0.313745 ± 0.000201 | 0.3142 |
| Yelp | 17,025,551 | 1,032,354 | marginal | 0.531447 ± 0.000541 | 0.5321 |
| Taobao | 13,981,096 | 2,406,071 | marginal | 0.595330 ± 0.000272 | 0.5958 |
| WikiLink | 27,635,253 | 3,073,045 | continuation | 0.559644 ± 0.000933 | 0.5625 |
