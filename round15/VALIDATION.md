# Validation panels and frozen Sum8 logits

Use the environment and compiled extensions from the
[build guide](../round12/README.md). Keep the pinned TGB-Seq checkout
on `PYTHONPATH`. The three graphs need the original CSVs, round 7
events, round 8 and 10 full test panels, and the five single-graph
Sum8 checkpoints and reciprocal-rank files from
[round 13](../round13/README.md). GoogleLocal additionally uses the
round 13 test audit. Set `LP_ROOT` to the same external data root.

Run from the code root with one visible CUDA device. The default command
builds the validation candidates, replays history and scores both splits.
It never fits the predictor.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 OMP_THREAD_LIMIT=4
for graph in Flickr YouTube GoogleLocal; do
    python -m round15.validation "$graph"
done
python -m unittest discover -v -s tests -p test_round15_validation.py
```

For separate stages append one or more of `candidates`, `features`, `val`
and `test` after the graph name, in execution order. The first two steps
run on CPU. Start `val` once `features` has completed. The `test` step
only needs the original inputs and can run independently.

## Fixed validation protocol

The [Flickr](https://huggingface.co/datasets/TGB-Seq/Flickr/tree/main),
[YouTube](https://huggingface.co/datasets/TGB-Seq/YouTube/tree/main) and
[GoogleLocal](https://huggingface.co/datasets/TGB-Seq/GoogleLocal/tree/main)
releases supply test negatives only. We reconstruct validation lists
using the TGB-Seq [preprocessing procedure](https://github.com/TGB-Seq/TGB-Seq/blob/c1ee801ea4301c2f944f5b3da10cbc5310fa4f68/tgb_seq/datasets/preprocess.py#L133-L139)
and its [NegativeSampler](https://github.com/TGB-Seq/TGB-Seq/blob/c1ee801ea4301c2f944f5b3da10cbc5310fa4f68/tgb_seq/LinkPred/negsampler.py).
For each graph the sampler starts at seed 0 and draws 100 destination
IDs per event for the entire validation partition in file order. Its
uniform integer range includes the minimum and excludes the maximum.
We take both bounds from training. They match the full destination range
on these graphs. The sampler redraws rows containing their own positive.
It allows repeated negatives and other positives of the same source at
the same timestamp. Every candidate position is retained.

Independently for each graph, `np.random.default_rng(1501)` samples
16,384 validation positions uniformly without replacement. We sort them
and take their precomputed lists. The last two columns below count sampled
lists with at least one repeated negative or at least one other positive
for the same source and time, respectively. The counts can overlap.

| Graph | Full validation | Full test | Repetitions | Other positives |
|---|---:|---:|---:|---:|
| Flickr | 875,742 | 609,679 | 361 | 132 |
| YouTube | 324,756 | 232,865 | 205 | 86 |
| GoogleLocal | 67,588 | 43,546 | 307 | 0 |

The original feature builders process every training and validation
event before each sampled timestamp, including unsampled events. All
events at the query timestamp are excluded. Replay receives the stream
up to the start of test. The three graphs use unit event weights.
Each frozen checkpoint uses its saved training normalization and the
round 13 Sum8 packing procedure. Test inference uses the original full
panels with all published negatives in the original order.

## Files and verification

Files live under `$LP_ROOT/runs/round15/<graph>/`. For each split,
`n` denotes the number of scored lists. Seeds `s` run from 0 to 4.

| File | Type and shape | Meaning |
|---|---|---|
| `val_rows.npy` | int64 [16384] | Zero-based rows of round 7 events |
| `val_ids.npy` | int32 [16384, 101] | Positive first, then 100 negatives |
| `val_x.npy` | float16 [16384, 101, 128] | Base features before normalization |
| `val_paths.npy` | uint8 [16384, 101, 8, 16] | History records before Sum8 packing |
| `val_logits_<s>.npy`, `test_logits_<s>.npy` | float32 [n, 101] | Raw Sum8 scores in candidate order |

Before writing each test file, the script checks the positive midrank
against the pinned TGB-Seq evaluator and requires exact equality of every
double-precision reciprocal rank with round 13. The three full test panels
give 886,090 comparisons per seed, or 4,430,450 across the five fits.
