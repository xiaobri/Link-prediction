# Five recurrent graphs for the round 15 extension

These are local sampled panels. Use them for comparisons among methods
scored here on the same queries. [Fei et al., Table 4](https://arxiv.org/pdf/2610.38385#page=14)
reports the same event counts, node counts, distinct timestamps and
rounded recurrence rates. The sampled metrics are specific to this
experiment. We lack the authors' exact evaluation files for these graphs.

## Inputs and units

| Graph | Nodes | Events | Times | Ordered pair seen earlier | Stored clock |
| --- | ---: | ---: | ---: | ---: | --- |
| Wikipedia | 8,227 / 1,000 | 157,474 | 152,757 | 88.41% | seconds |
| Reddit | 10,000 / 984 | 672,447 | 669,065 | 88.32% | milliseconds |
| LastFM | 980 / 1,000 | 1,293,103 | 1,283,614 | 88.01% | seconds |
| UCI | 1,899 | 59,835 | 58,911 | 66.06% | seconds |
| Flights | 13,169 | 1,927,145 | 122 | 79.50% | seconds |

* Wikipedia, Reddit and LastFM use [JODIE](https://snap.stanford.edu/jodie/)
  CSVs and the [DyGLib one-based bipartite mapping](https://github.com/yule-BUAA/DyGLib/blob/3aacc36b94b8d2d8293d70a74fdf6d39089b4163/preprocess_data/preprocess_data.py#L56-L82).
  The two node counts give source and destination sizes.
* UCI uses a [public copy of the processed interaction table](https://github.com/LearningJ/temporal-dataset/blob/5d3c3a665d0ea9e6e60a026e81b6dd34223ffbc6/ml_uci.csv).
  Both endpoints already use IDs starting at one.
* Flights uses the original `Flight/covid_20200301_20200630.csv` in
  [TASER's](https://github.com/facebookresearch/taser-tgnn)
  [Flight archive](https://drive.google.com/file/d/1tEDQJLKF1SzFlhz6IAi8G-xMH5MQA-d9/view).
  Preserve file order, increment both node IDs by one and multiply days
  0 through 121 by 86,400. Each daily route is one observation, including
  loops. The table contains 395,072 distinct directed pairs and matches
  the [DGB daily aggregation](https://openreview.net/attachment?id=1GVpwr2Tfdg&name=supplementary_material#page=15).
  The archive also contains a resorted `edges.csv` and a separate split
  which we leave unused. The larger TGB graph `tgbl-flight` has a separate
  experiment.
* All inputs preserve original row order, every event and all timestamp
  ties. Every event has unit weight. The script checks SHA-256 digests
  before reading. Aggregate agreement cannot establish byte identity with
  an unreleased input or the order of ties used by another implementation.

## Evaluation queries

Follow CRAFT's [non-TGB loader](https://github.com/luyi256/CRAFT/blob/81590a78dddf1f0f589bc710fec2effd83f6cd5a/utils/DataLoader.py#L246-L285).
The training and validation endpoints include all events at or below the
70th and 85th time quantiles respectively. No timestamp straddles a split.
Sample 4,096 event rows from each held-out split without replacement with
NumPy `default_rng(1501)` for validation and `default_rng(1502)` for test.
Sort selected indices. All earlier events still enter the history. No event
at the query timestamp is available to the model.

Use the CRAFT [evaluation seeds](https://github.com/luyi256/CRAFT/blob/81590a78dddf1f0f589bc710fec2effd83f6cd5a/train_link_prediction.py#L331-L339)
and [collision check](https://github.com/luyi256/CRAFT/blob/81590a78dddf1f0f589bc710fec2effd83f6cd5a/utils/utils.py#L802-L809).
Start with the sorted full-stream destination catalog, a transductive
assumption for candidate generation. Remove every neighbor of the source
at the exact query time in [either direction](https://github.com/luyi256/CRAFT/blob/81590a78dddf1f0f589bc710fec2effd83f6cd5a/utils/utils.py#L531-L540).
Draw 100 destinations without replacement, consuming a draw for every
row in file order with NumPy `RandomState(1)` for validation and
`RandomState(2)` for test. The local implementation precomputes each
pool size, advances the random generator on unscored rows and materializes
only sampled lists. Each saved list begins with the observed destination.
These five panels use regenerated candidates.

## Fitting Sum8

| Graph | Training | Validation | Test | Fixed training prefix | Unique sampled training rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wikipedia | 110,232 | 23,621 | 23,621 | 66,140 | 41,739 |
| Reddit | 470,713 | 100,867 | 100,867 | 282,428 | 131,072 |
| LastFM | 905,172 | 193,965 | 193,966 | 543,104 | 131,072 |
| UCI | 41,884 | 8,975 | 8,976 | 25,131 | 16,745 |
| Flights | 1,359,922 | 279,399 | 287,824 | 821,804 | 131,072 |

Use the [single-graph schedule](../round11/train.py) and
[Sum8](../round13/model.py) for seeds 0 to 4, with no validation-based
checkpoint selection. Extend the training prefix to the end of the
timestamp at the 60% row. Draw 131,072 rows from the suffix using seed
1207. Wikipedia and UCI require replacement. Each repeated occurrence
gets a fresh negative draw. Use the fixed training panel for 12 shuffled
passes of 256 batches of 512 queries. AdamW uses 0.003 for 2,304 updates
and 0.0006 for the remaining 768.

Use [the training sampler](../round7/sparse.cpp) with seed 914. Use up to
50 previous destinations of each source from the prefix. Draw the other
negatives from the inclusive training destination ID interval, excluding
the prefix neighbors. All 100 negatives must be distinct and avoid every
positive of that source at the same timestamp, including unsampled rows.
Training receives only the training stream.

Reddit spans 2,678,390,016 ms. Truncating times to seconds before grouping
would merge 669,065 distinct timestamps into 588,915. Keep the millisecond
clock in int64 for splits, filtering and the age gate. Diffusion uses a
centered millisecond clock with a correspondingly rescaled half-life.
For Sum8, the three replay kernels are compiled temporarily with an extra
group column for exact history admission. Their original feature equations
still use integer seconds. Interactions within one second can therefore
have zero elapsed seconds even when the earlier one is visible.

## Reproduction

Use the [round 11 environment](../round11/README.md) with the compiled
round 7–9 extensions, a C++17 compiler and one visible CUDA device per fit.
Place the three lowercase JODIE CSVs in `$LP_ROOT/data/jodie/` and
`ml_uci.csv` and `taser.zip` in `$LP_ROOT/runs/round15-extra/sources/`.
From the repository root run the following commands.

```bash
set -euo pipefail
export OMP_THREAD_LIMIT=6 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p 'test_round15_small*.py' -v
python -m round15.small Wikipedia Reddit LastFM UCI Flights
for GRAPH in Wikipedia Reddit LastFM UCI Flights; do
    CUDA_VISIBLE_DEVICES=0 python -m round15.small_fit "$GRAPH"
done
```

Each `$LP_ROOT/runs/round15-extra/<graph>/` directory holds the event
stream, split metadata, sampled row indices, candidate IDs, five
checkpoints and per-split float32 logits of shape `[4096, 101]` for each
seed. Shared float32 count arrays have shape `[4096, 101, 3]` and contain
Base columns 17 and 18 (log-transformed distinct incoming and outgoing
neighbors) followed by the number of occupied path slots divided by eight.

### Run checks

* Cross-checked sampled validation and test negatives against CRAFT's
  original neighborhood and negative samplers on these inputs.
* Checked all 65,536,000 training negative positions for simultaneous
  positive collisions. None were present.
* Reconstructed the first time of every directed pair. Both saved degree
  fields matched float16-rounded `log1p` counts at all 4,136,960 held-out
  candidate positions. The third field is derived directly from the path
  masks.
* Verified the graph and seed of all 25 checkpoints, the update counts
  and the shape, dtype and finiteness of every saved logit array.
