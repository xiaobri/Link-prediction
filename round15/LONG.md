# Strict propagation on review and coin

These are the sampled TGB extension panels. Each split contains 4,096
queries. All events strictly before each query timestamp remain eligible
for propagation, including earlier unsampled events. The protocol uses
the time-decay PPR parameters from Fei et al., Table 5.

| Graph | Half-life in days | Restart | Steps | Candidates |
| --- | ---: | ---: | ---: | ---: |
| review | 90 | 0 | 31 | 101 |
| coin | 1 | 0.9 | 9 | 21 |

## Reproduce

Set `LP_ROOT` to the data root and prepare the extension panels first.
Inputs are `runs/round7/<graph>/events.npy` and the validation and test
`*_rows.npy` and `*_ids.npy` files in `runs/round15-extra/<graph>`.
The CUDA build uses nvcc with C++17 and targets the RTX A6000 (SM 8.6).
The Python dependencies are NumPy and SciPy.

```sh
CUDA_VISIBLE_DEVICES=6,7 python -m round15.long review --device 0
CUDA_VISIBLE_DEVICES=6,7 python -m round15.long coin --device 1
CUDA_VISIBLE_DEVICES=6 LP_TEST_CUDA=1 python -m unittest discover -s tests -p 'test_round15_long.py' -v
```

Each run combines the chronologically ordered validation and test
queries for execution, then publishes separate `val_flow.npy` and
`test_flow.npy` files atomically in the graph's extension directory.
A position contains three float64 values in the order PPR score,
largest contribution, and sum of squared contributions.

## History and contribution calculation

Self-loops are discarded. Each undirected node pair stores a chronological
prefix sum of its event weights. For half-life H in seconds an event at
time t has weight 2^((t − T)/H). The common reference T is the final query
time. Replacing T by any individual query time multiplies every active
edge weight by the same positive factor, which cancels in each row of the
transition matrix.

Each event activates at the first sampled query strictly later than that
event. A CUDA block of 128 query columns shares the sparse graph index.
For a pair that changes inside the block, each column reads the appropriate
prefix sum. Each column computes its own degrees and propagates from its
own source. Segments of at most 64 incoming neighbors per vertex are
reduced in a fixed order.

For candidate v, each distinct delivering neighbor h contributes
`(1 − alpha) p[K−1,h] P[h,v]`. The maximum and sum of squares use these
contributions directly, with the original transition denominators.
Restart adds alpha to the source score only. Isolated rows have zero
outgoing mass.

## Checks on the sampled panels

The program checks nonnegativity and moment bounds at every position.
For each split it also rebuilds the first, middle and last queries from
their raw event histories with SciPy using the actual query ages.
The table gives maximum absolute differences across both splits.

| Graph | Candidate positions rebuilt | Score | Maximum | Sum of squares |
| --- | ---: | ---: | ---: | ---: |
| review | 606 | 2.17e-19 | 2.96e-21 | 6.46e-26 |
| coin | 126 | 3.47e-17 | 4.16e-17 | 3.04e-18 |

The CUDA tests cover ties that span two blocks, repeated events in both
directions, repeated candidates, isolated nodes, a high-degree vertex,
and an incomplete final block. They compare with independent sparse
matrix calculations and with a truncated query panel.
