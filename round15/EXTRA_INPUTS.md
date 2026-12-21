# Frozen Sum8 inputs for six additional graphs

Use the [build environment](../round12/README.md), including both pinned
evaluators and the native replay extensions. Keep `LP_ROOT` outside the
source tree. This stage reads the following earlier outputs.

* All six graphs need round 7 events and test candidate lists, round 8
  test features, round 10 eight-slot test records, and five **single-graph**
  round 13 Sum8 checkpoints and test reciprocal-rank files. Use
  [round 13](../round13/README.md) with the local fits for the TGB v2
  targets. The transfer fits are unused.
* Yelp, Taobao and WikiLink also need the round 13 training split audits
  and [PPR sample positions](../round13/PPR.md).
* Review, Coin and Flight need the round 7 validation lists and both
  splits' multiplicities, plus round 8 and 10 validation inputs.

Run from the code root with one visible CUDA device. The command reads
the old panels without modifying them. It fits no new weights.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 OMP_THREAD_LIMIT=4
for graph in Yelp Taobao WikiLink review coin flight; do
    python -m round15.extra_inputs "$graph"
done
python -m unittest discover -v -s tests -p test_round15_extra_inputs.py
```

Append one or more steps after the graph name to split the work.
`candidates` writes the two sampled lists. The CPU step `features`
replays the missing TGB-Seq validation histories. Then `val` and `test`
write the count fields and logits. The test step only requires the
candidate step and the original panels.

## Sampling and alignment

Each graph contributes 4,096 validation and 4,096 test events. Within
each original split we sort a uniform sample of event positions without
replacement. A fresh NumPy `default_rng` uses seed 1501 for validation
and 1307 for test. The event sample only limits the queries to score.
The history for each query contains every strictly earlier interaction.

For **TGB-Seq** we check the sampled test positions against the stored
round 13 positions by exact equality. We retain all 100 published test
negatives per event. Validation uses the [initial protocol](VALIDATION.md)
with the same seed-zero TGB-Seq sampler applied to the entire validation
partition before indexing. The sampler uses the half-open training
destination range. WikiLink has a training maximum of 1,300,997, two
less than its full-stream maximum. This choice keeps the negative range
independent of later data. Some negatives repeat and some identify other
positives at the same time. We keep all positions. The table counts
affected lists out of 4,096, in validation and test order.

| Graph | Repeated negative, val / test | Other simultaneous positive, val / test |
|---|---:|---:|
| Yelp | 53 / 58 | 0 / 0 |
| Taobao | 27 / 25 | 0 / 0 |
| WikiLink | 13 / 18 | 8 / 14 |

For **TGB v2** the original panels group equal (source, destination,
timestamp) triples. We recover split lengths from their multiplicities,
sample original events, and look up each triple in the stored table
ordered by timestamp, source and destination. This gives the official
validation and test negatives and the earlier feature rows. Sampled
event rows stay strictly increasing. Mapped panel indices can repeat.
Flight has 4,089 distinct validation triples and 4,087 distinct test
triples in the two samples. Each sampled event contributes once.

## Outputs and checks

The directory `$LP_ROOT/runs/round15-extra/<graph>/` holds the following
arrays with `split` equal to `val` or `test`. Each has 4,096 rows.
Candidate width is 21 on Coin and Flight and 101 elsewhere.

| File suffix | Type and trailing dimensions | Content |
|---|---|---|
| `_rows.npy` | int64 | Zero-based rows in the round 7 event array |
| `_indices.npy` | int64 | Original panel indices for every reused panel |
| `_ids.npy` | int32 [width] | Positive in column zero and all negatives in order |
| `_counts.npy` | float32 [width, 3] | Base fields 17 and 18 (zero-based), then valid record count divided by eight |
| `_logits_<s>.npy` | float32 [width] | Raw Sum8 scores for seed 0 to 4 |

New TGB-Seq validation panels also include `val_x.npy` and `val_paths.npy`
and have no earlier panel indices. The three native replay calls run in
parallel and copy the first 32 Base fields after joining, following
round 13. Existing panels supply all other inputs.

Sum8 uses each graph's saved training normalization. For reused inputs
we retain round 13 matrix dimensions for full and partial batches by
temporarily repeating rows, then discard all padding outputs. The scorer
acts independently on candidates. Before saving each test file the
script checks the benchmark evaluator and compares every reciprocal
rank with the corresponding stored value from round 13. All 122,880
comparisons matched across the six graphs and five seeds.
