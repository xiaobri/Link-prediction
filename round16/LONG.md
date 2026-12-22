# Full TGB review and coin panels

These runs use time-decay PPR with the published parameters already set in
[Round 15](../round15/LONG.md). They score every test event of the two TGB v2
graphs. No fitted ranker is needed.

| Graph | Test events | Distinct triples | History snapshots | Propagations | Lists per query |
| --- | ---: | ---: | ---: | ---: | --- |
| review, strict | 728,919 | 720,634 | 577 | 423,545 | official 100 negatives, uniform 100 |
| review, strict with separate roles | 728,919 | 720,634 | 577 | 423,545 | official 100 negatives, uniform 100 |
| coin, strict | 3,421,411 | 3,360,267 | 224,522 | 2,930,768 | official 20 negatives, uniform 100 |
| coin, paper batches | 3,421,411 | 3,360,267 | 1,661 | 1,575,325 | official 20 negatives |

## Run and verify

Use the project Python environment with NumPy, SciPy, the pinned TGB checkout
on `PYTHONPATH`, and `nvcc` for the RTX A6000 (SM 8.6). Set `LP_ROOT` to the
external data root. Each graph needs the original Round 7 `events.npy`,
`test_rows.npy`, `test_ids.npy` and `test_mult.npy`. Strict audits also need
the Round 15 sampled row, index, candidate and flow arrays. The example
assumes four visible GPUs. Omit `--devices` for one GPU.

```bash
python -m round16.protocol review coin
python -m round16.long review --uniform --devices 0 1 2 3
python -m round16.long review --uniform --roles --devices 0 1 2 3
python -m round16.long coin --uniform --devices 0 1 2 3
python -m round16.long coin --paper --devices 0 1
python -m round16.long_audit review
python -m round16.long_audit review --roles
python -m round16.long_audit coin
python -m round16.long_audit coin --paper
LP_TEST_CUDA=1 python -m unittest discover -v -s tests -p 'test_round16_long.py'
```

A strict run writes `$LP_ROOT/runs/round16/<graph>/test_flow.npy` in the original
Round 7 triple order. The three float64 fields are total PPR, largest
last-hop contribution and sum of squared contributions. With `--uniform`,
the columns hold the positive, all official negatives and then the 100
new negatives. Evaluate each list with its own negatives and the shared
positive. Coin's `--paper` run produces `paper_flow.npy` with only the
official columns. An existing final array is protected against replacement.

## Review node roles

[Tables 4 and 6 of the paper](https://arxiv.org/pdf/2610.38385#page=14)
describe review as bipartite. Round 7 keeps the shared TGB identifiers.
In the local stream 352,636 distinct source labels and 298,590 distinct
destination labels overlap at 298,589 values. The `--roles` diagnostic
adds 352,637 (one more than the greatest source ID) to every destination
in the event stream and to every candidate. It writes `role_flow.npy`
separately. Both candidate lists, timestamps and multiplicities are
unchanged. The node convention is the only experimental change.

This turns all 34 numeric self-interactions into edges between different
nodes. Conversely, 10,173,460 official negative positions across distinct
test triples have labels that never occur as destinations in the full
stream. Their target-side nodes are isolated under this convention. Those
positions remain in the lists and take part in ties. The graph has
4,730,221 distinct undirected pairs before the last test timestamp under
separate roles, versus 4,729,089 under shared identifiers. With zero
restart and disjoint partitions the walk alternates between source and
destination roles. Only the receiving partition needs an update at each
step. The CUDA tests compare that optimization against full propagation.

After restoring multiplicities, 11,466,177 of the 72,891,900 official
negative positions (15.73%) have no earlier destination-side interaction
at the prediction timestamp. The uniform lists have zero such negatives
by construction. Among positives, 14,125 of 728,919 events (1.94%) have
no earlier destination-side interaction. These counts describe candidate
support and use no scores.

| Review representation | Official MRR | Uniform MRR | Changed official ranks | Changed uniform ranks |
| --- | ---: | ---: | ---: | ---: |
| Shared IDs | 0.383938 | 0.476108 | 0 | 0 |
| Separate roles | 0.370325 | 0.478821 | 410,832 | 373,175 |

The separate-role run agrees with the paper's reported 0.3703 after rounding
the full-precision MRR. This diagnostic was added after observing a discrepancy
on the shared graph. It identifies a node convention consistent with the
reported score. The aggregate match alone cannot establish implementation
identity. Keep results from other predictors on the shared graph paired
with the shared-ID PPR arm when comparing methods under identical inputs.

## Chronology and grouping

The strict snapshot at time t contains all events earlier than t. Review
uses 31 steps with no restart and a 90-day half-life. Coin uses nine steps,
restart 0.9 and a one-day half-life. Both sum decayed weights over repeated
interactions, ignore loops and propagate on the undirected graph.

Coin's paper comparison starts at the first test event, takes 2,048 raw
events and includes the rest of the final timestamp. The last batch may
be shorter. All queries within a batch use history preceding its first
timestamp. Original event times are preserved when computing decayed edge
weights for later batches. Repetitions count toward the batch size before
triple compression.

For either schedule, lists with the same source and cutoff share the full
propagation. Their candidate positions remain separate. The first hop
can visit the source neighbors directly because the adjacency has one
entry per pair and no loops. Later hops use the deterministic CSR
reductions from [Round 15](../round15/long.cu). Each GPU slot uses
its own active-edge prefix and degree vector. Group sorting is reversed
before output. Distinct triples are weighted by the count of original
events when computing MRR.

## Resume and audit

Identical commands can reuse completed chunks in `test_flow_parts` or
`paper_flow_parts` after interruption. The cache key includes the event,
row, cutoff and candidate arrays, PPR settings, chunk size and propagation
code. Do not run the same output concurrently. The default chunks hold
4,096 source-snapshot pairs on review and 16,384 on coin. A partial output
is renamed only after all chunks have passed moment checks.

[The audit](long_audit.py) compares strict results on all 4,096 prior
sampled events per graph against the archived official lists and replays
both lists with the ungrouped GPU implementation. It checks positive
midranks exactly. For each schedule it also rebuilds three snapshots
from the raw event stream using SciPy, checks all last-hop moments,
and compares event-weighted MRR with the TGB evaluator on expanded
blocks of repeated triples. The separate-role audit reuses Round 15's
sampled events and lists, recalculates reference scores on the shifted
graph, and counts rank changes relative to the shared graph.

## Local validation and timing

The two review runs matched every sampled midrank on each candidate
list under the ungrouped reference implementation. The maximum absolute
score error against three independent SciPy snapshots was below 3.26e-19
for shared IDs and 1.52e-18 for separate roles. The batch-aligned coin
run yielded 0.812914 MRR, with maximum snapshot score error below 1.57e-17.
The strict coin run matched all 4,096 sampled midranks on both lists. Its
maximum absolute score error against the SciPy snapshots was below 1.22e-17.

| Coin history and negative list | MRR |
| --- | ---: |
| 2,048-event batches, official 20 | 0.812914 |
| Strict timestamps, official 20 | 0.825719 |
| Strict timestamps, first 20 uniform draws | 0.923205 |
| Strict timestamps, all 100 uniform draws | 0.877790 |

Updating the official list's history at each timestamp changed 130,259
positive ranks. The weighted MRR difference was +0.012804. The last two
rows also change the negative distribution, and the final row changes the
number of negatives.

Elapsed times below cover scheduled propagation chunks, moment checks
and per-chunk cache writes. They exclude graph indexing, CUDA compilation,
the final output flush and the subsequent independent audit. The runs
shared RTX A6000 devices with other work. These observations are for
resource planning and do not measure controlled speed differences.

| Graph and condition | GPUs | Elapsed seconds |
| --- | ---: | ---: |
| review, shared | 4 | 374.54 |
| review, separate roles | 4 | 557.65 |
| coin, paper batches | 2 | 593.10 |
| coin, strict | 4 | 1,037.81 |
