# Round 13 · Time-decay PPR

## Fixed plan

Before scoring, fix the [Fei et al. paper](https://arxiv.org/pdf/2610.38385#page=15) Table 5 settings below. No test-based model or hyperparameter selection. The primary graphs are Flickr and YouTube. Additional TGB-Seq graphs are evaluated as their audited candidate panels and compute permit.

| Graph | Pair aggregation | Half-life, days | Restart probability | Steps |
| --- | --- | ---: | ---: | ---: |
| Flickr | latest | 7 | 0.10 | 3 |
| YouTube | latest | 14 | 0.05 | 5 |
| GoogleLocal | sum | infinity | 0.10 | 9 |
| Yelp | latest | 180 | 0.05 | 7 |
| Taobao | latest | 1 | 0.10 | 5 |
| WikiLink | sum | infinity | 0.20 | 5 |

All queries at time t use the full history strictly before t. Use the existing round7 test panel in its original order with duplicates intact. Treat non-loop interactions as undirected. Initialize at the source, iterate Equation 2 and rank the supplied candidates by the resulting probabilities using the official midrank rule. Report full test MRR when available and retain both candidate scores and per-query reciprocal ranks. This is an independent CPU implementation. The paper uses timestamp-aligned batches for GoogleLocal, Yelp and Taobao. Here those three graphs will use strict per-timestamp refresh for consistency with the project.

Before scoring Yelp, Taobao and WikiLink, fix a separate sample for each.
Take 4,096 distinct test positions uniformly without replacement via
`np.sort(np.random.default_rng(1307).choice(n, 4096, replace=False))`.
These queries use all their original candidates and every prior interaction,
including earlier test interactions outside the sample. If the measured
propagation time times n/4096 exceeds 720 seconds, report this sample with
the other methods restricted to exactly these rows. This is a heuristic
cost estimate, since full runs can share same-source work within time groups.
Make the full-run decision on timing alone. The first three graphs use
their full test panels.

## Reproduction

Set LP_ROOT and PYTHONPATH as in [round 11](../round11/README.md). Use the
existing round 7 panel layout from [round 11](../round11/prepare.py) and
[round 13](data.py), including the original TGB-Seq test negatives. The
four new streams require the completed round 13 test audit. Use Python 3.10,
NumPy, g++ with OpenMP, and the official TGB-Seq evaluator. The additional
independent audit needs SciPy.

```bash
python -m unittest discover -s tests -p 'test_round13_ppr*' -v
OMP_THREAD_LIMIT=48 python -u -m round13.ppr Flickr YouTube --threads 48
OMP_THREAD_LIMIT=16 python -u -m round13.ppr GoogleLocal --threads 16
python -m round13.ppr_audit Flickr YouTube GoogleLocal
OMP_THREAD_LIMIT=48 python -u -m round13.ppr --sample Yelp Taobao WikiLink --threads 48
python -m round13.ppr_audit --sample Yelp Taobao WikiLink
```

The same scorer accepts Yelp, Taobao and WikiLink. It refuses to replace
completed runs. Use one process per graph at most, with an aggregate thread
budget suited to the host. Native code compiles in a temporary directory.
The script never requests a GPU.

Each completed graph in `runs/round13/ppr/<name>/` has three files.
`test_scores.npy` is float64 with shape (queries, 101), in the exact order
of `test_ids.npy`, including column 0 for the positive. `test_rr.npy`
contains one float64 reciprocal rank per row of `test_rows.npy`.
`test.json` records the settings, number of queries, MRR, hashes over the
raw contiguous array data, requested threads and elapsed time including
graph construction and any compilation. Timing excludes the official
comparison, serialization and audit. Use this file as the completion marker.
Sample runs instead write `sample_test_scores.npy`, `sample_test_rr.npy`,
`sample_test_positions.npy` and `sample_test.json`. Positions index
`test_rows.npy` starting at zero. Never combine these with full-panel
summaries as if all methods had been evaluated on all rows.

## Implementation and validation

No runnable author code was identified in the [preprint](https://arxiv.org/abs/2610.38385)
or by searching GitHub for the complete title. We fixed the published
hyperparameters directly and did not rerun the validation search.

For an event at time s, store weight 2^((s−s0)/h), where s0 is the first
event time and h is the half-life in seconds. This cancels the common
query-time factor under row normalization. When the aggregation is latest,
add the increment over the previous weight for the same undirected pair.
The increments sum to its newest weight. With sum aggregation, include the
whole event weight each time. Ignore input self-loops.

Taobao has a one-day half-life and a small number of widely separated
timestamps. Its full stream covers more than 7,000 half-lives. We retain
those events, computing intermediate weights, degrees and propagation in
extended precision (`long double` on Linux x86-64), then storing float64
candidate scores. The other five configurations use float64 throughout.
The runner checks the available exponent range before scoring.

Shared CSR storage has per-worker offsets exposing edges strictly before
each query time. Each worker maintains the corresponding prefix degrees.
Same-source queries at the same time share propagation. Exact sparse pushes
compute early steps. The remaining one to three steps are evaluated by
summing incoming probabilities only where needed, caching intermediate
values shared among candidates. This changes evaluation order without
truncating walks, pruning small scores, or adjusting the published depth.
The scorer includes the explicit source restart at each step. Isolated nodes
have zero outgoing probability. Every reported reciprocal rank is checked
against the official evaluator after conversion to float32. The separate
audit reconstructs each of three fixed snapshots with age-based weights and
full-vector SciPy multiplication and checks all saved ranks and hashes.

## Full test results

| Graph | Test queries | Local MRR | [Paper Table 1](https://arxiv.org/pdf/2610.38385#page=6) |
| --- | ---: | ---: | ---: |
| Flickr | 609,679 | 0.719278 | 0.7193 |
| YouTube | 232,865 | 0.705594 | 0.7056 |
| GoogleLocal | 43,546 | 0.678964 | 0.6589 |

Flickr and YouTube reproduce the displayed values within rounding. An
earlier direct push implementation scored the saved Flickr panel. The
current implementation reproduces every one of its reciprocal ranks, with
maximum absolute candidate-score difference below 7e−16. The nine
independent SciPy checks across these three datasets have maximum absolute
error below 8e−18. GoogleLocal uses per-timestamp updates here. The paper
groups approximately 256 events for that dataset. The observed MRR
difference therefore does not by itself establish an implementation error
or an improvement over the published method.

### Additional GoogleLocal update check

After observing the strict result above, fix a single diagnostic based on
[Appendix B](https://arxiv.org/pdf/2610.38385#page=15). Starting with the
first test query, take 256 events and extend each batch to the end of the
last timestamp, retaining the final short batch. Use the history at the
start of that batch for all its queries. The paper does not specify every
boundary detail. For this graph the half-life is infinite, so the scoring
code can group test times without changing any event weight. Save this
diagnostic separately under `batch256_test`. Keep the strict score for all
model comparisons.

```bash
python -m round13.ppr --batch-check GoogleLocal --threads 16
python -m round13.ppr_audit --batch-check GoogleLocal
```

The fixed batch check yielded **0.658857** MRR, matching 0.6589 after
rounding. Updating per timestamp changed 3,183 of 43,546 reciprocal ranks
and raised mean MRR by 0.020107. This isolates the effect of history
refresh on this graph for this scorer. Both schedules passed the official
rank checks and independent sparse-matrix checks.

## Matched samples

These are estimates on 4,096 uniformly selected queries per graph. The last
column is the screening estimate used for the time budget, extrapolated
linearly from measured sample propagation on 48 threads. It excludes graph
setup and is not a timed full run.

| Graph | Population | Sample MRR | Estimated full seconds |
| --- | ---: | ---: | ---: |
| Yelp | 1,032,354 | 0.725452 | 39,261 |
| Taobao | 2,406,071 | 0.725343 | 2,348 |
| WikiLink | 3,073,045 | 0.861480 | 40,682 |

All three estimates exceeded the 720-second screening limit. The audit
recomputed candidate scores independently on the first, middle and last
selected queries per graph. The largest absolute difference across these
nine checks was below 9e−19. The Taobao audit includes a sampled query more
than 2,800 days after the start of the stream.
