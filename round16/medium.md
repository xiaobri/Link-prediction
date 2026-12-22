# Full Yelp and WikiLink panels

[The GPU scorer](medium.cu) uses the [Round 13 parameters](../round13/PPR.md).
Yelp has seven steps, restart probability 0.05, a 180-day half-life and the
latest observation of each unordered pair. WikiLink has five steps, restart
probability 0.2 and unweighted interaction counts. Both ignore self-loops.
Every test event contributes once.

| Graph and history | Events | Distinct cutoffs | Distinct source and cutoff pairs | Negative lists |
| --- | ---: | ---: | ---: | --- |
| Yelp, strict | 1,032,354 | 1,018,756 | 1,032,347 | Official and uniform |
| Yelp, paper batches | 1,032,354 | 505 | 824,487 | Official |
| WikiLink, strict | 3,073,045 | 96 | 1,081,208 | Official and uniform |

The strict cutoff is the query timestamp. Yelp's batch comparison groups
2,048 test events at a time and extends each batch through its final timestamp.
Every event in the batch sees the same history, strictly before its first
timestamp. The cutoff determines which edges are active. Their original
timestamps determine the weights.

## Run and verify

Use the existing Round 7 layout for TGB-Seq events and official lists under
`$LP_ROOT/runs/round7/<graph>`. The strict comparison also reads the Round 15
archived sample under `$LP_ROOT/runs/round15-extra/<graph>`. Use the project
environment with SciPy, the pinned TGB-Seq checkout on `PYTHONPATH` and CUDA
Toolkit 12.6 for RTX A6000. The scorer compiles in a temporary directory.

```bash
set -euo pipefail
python -m round16.protocol Yelp WikiLink
for graph in Yelp WikiLink; do
    CUDA_VISIBLE_DEVICES=0 python -m round16.medium "$graph"
    python -m round16.medium_audit "$graph"
done
CUDA_VISIBLE_DEVICES=0 python -m round16.medium Yelp --paper
python -m round16.medium_audit Yelp --paper
LP_TEST_CUDA=1 python -m unittest discover -v -s tests -p 'test_round16_medium.py'
```

Start identical `round16.medium` commands with different visible GPU IDs
for concurrent workers. Workers use exclusive file locks to claim the next
available 8,192-event shard. Rerun after interruption to resume. The shard
directory is keyed by the event stream, rows, candidates, cutoffs, scoring
code, PPR settings and chunk size. The last worker assembles the complete
array in original query order. Existing final arrays are reused. Use a
separate `LP_ROOT` when changing the protocol.

The strict array at `$LP_ROOT/runs/round16/<graph>/test_flow.npy` is float64
with dimensions (events, 201, 3). It contains a positive, 100 official
negatives, then 100 [uniform negatives](protocol.py). Evaluate each
100-negative list separately with the same positive. Yelp's `paper_flow.npy`
contains only the first 101 positions. The final dimension stores PPR,
maximum last-hop contribution and the sum of squared contributions from
distinct neighbors. Retaining all three arrays and their shards takes
about 45 GB.

## Scoring and checks

The history index stores one record per undirected pair with a chronological
prefix for each changing edge and degree. Queries sharing a source and cutoff
within a shard share intermediate probabilities. The first steps propagate
forward from the source. The last two steps evaluate only the candidates
and their direct neighbors. On Yelp every destination lies on the opposite
side of a bipartite graph from the source. A restart at an odd step leaves
an even number of steps and cannot reach a destination. The scorer checks
this partition before omitting those restarts.

Parallel float64 addition may differ in the final bits across GPU runs.
[The audit](medium_audit.py) checks three full candidate lists per schedule
against independently reconstructed SciPy snapshots and verifies every
positive midrank against the TGB-Seq evaluator. It also compares the 4,096
prior strict queries per graph against the archived official lists,
scores, moments and ranks. Use `--prepare` to build the independent snapshots
while the GPU workers run, then rerun the audit without this option.

## Verified MRR

| Dataset | Paper refresh with official negatives | Strict with official negatives | Strict with uniform negatives |
| --- | ---: | ---: | ---: |
| Yelp | 0.722816130 | 0.735748118 | 0.735751653 |
| WikiLink | 0.861649245 | 0.861649245 | 0.861661557 |

WikiLink already uses one update per timestamp in the paper. The two official
columns for that graph refer to the same run. Yelp's difference between those
columns follows from changing the history refresh alone. The 8,192 archived
strict midranks matched exactly. Across nine SciPy snapshots the maximum
absolute error of any score or last-hop moment was below 9e-19.
