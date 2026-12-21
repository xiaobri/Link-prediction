# Eight-record pooling and diffusion controls

## Reproduction

Run from the project root. Follow the environment section in
[the original guide](../round12/README.md) (also the root README of the
anonymous archive). Use the pinned TGB and TGB-Seq checkouts there.
Rebuild with `./build.sh` and run `./run_tests.sh`. SciPy 1.15.3 was used for
the independent PPR audit. Allow about 1.3 TiB of free space for all rounds.
Use a fresh LP_ROOT when changing any data, code, training or sampling.
Paths below are relative to the project root.

* For Flickr and YouTube, reproduce the single-graph runs through the
  round12 matrix stage. For Review, Coin and Flight, use the original
  transfer checkpoints and the round12 online scaler. Existing weights,
  timestamps and predictions are read only. For the four new graphs no
  training on the earlier five graphs is required.
* To reproduce only one new graph, fetch its two files, prepare both
  splits and pass the graph name to `./round13/run.sh`. Input paths
  and SHA-256 checks are in `round13/data.py`. The default preparation is
  sequential. A parallel replay needs additional RAM.
* Each formal neural job uses a single visible CUDA GPU. Set GPUS to the
  space-separated physical GPU numbers available for simultaneous jobs.
  Multi-GPU evaluation partitions the seeds. Metrics use full candidate lists.

```bash
set -euo pipefail
export PYTHON="${PYTHON:-python3}" GPUS="0 1 2 3 4 5 6 7"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export OMP_THREAD_LIMIT=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
./round13/fetch.sh
for graph in GoogleLocal Yelp Taobao WikiLink; do
    "$PYTHON" -m round13.data "$graph" train test
done
./round13/run.sh
```

The default runs 235 additional fits. Each checkpoint includes the method,
source graphs, seed, completed schedule and normalization. Existing matching
checkpoints are reused. The primary contrast is Mean8 minus Wide. Sum8 provides a second
comparison at the same eight-record budget. The four-slot methods consume a prefix verified
against a separate four-slot replay. The `swap` control applies Mean8 with
frozen Wide parameters. A record column sums to at most 2040, so an fp16
sum of the unscaled bytes is exact. The compressed cache is materialized on
the GPU for training and cached timing. Joint evaluation keeps the original
records on disk for all methods and packs each chunk once on the GPU.
Only the path portion of the cache shrinks from 128 to 32 bytes per
candidate. Including 256 bytes of Base fields the input shrinks from 384
to 288 bytes. Timing excludes host I/O, replay, metrics and diffusion.

## External controls and score combination

Run the independent [PPR](PPR.md) and [smoothed-count](COUNT.md)
procedures after data checks. PPR uses fixed published configurations.
The count baseline performs its own training and validation. Only the test
protocol is shared. Preserve the original lists, their duplicates and full
strictly prior history. The mixture averages list probabilities with equal
weights. Each seed produces a separate score and rank.

```bash
for graph in Flickr YouTube GoogleLocal; do
    "$PYTHON" -m round13.combine "$graph"
    "$PYTHON" -m round13.report external "$graph"
done
for graph in Yelp Taobao WikiLink; do
    "$PYTHON" -m round13.combine "$graph" --sample
    "$PYTHON" -m round13.report sample "$graph"
done
```

In a full PPR run for any of the latter three, repeat the two commands
without `--sample` and use `external` in place of `sample`. Never
compare a sampled number to a population estimate as if paired.

## Outputs

Each graph has a directory under `$LP_ROOT/runs/round13`. The
`single.json`, `transfer.json`, `online.json`, `external.json` and
`sample.json` files apply to their respective panels. Each includes
the number of events, queries, time blocks, seed MRRs and paired intervals.
For deterministic PPR the same observations enter each seed pairing.
Smoothed-count seeds index its own training draws. Intervals are conditional
sensitivity analyses. Sample intervals condition on the realized sample.
The block bootstrap uses fixed graph-specific seeds in this round.
See `round13/PLAN.md` for the sequence of design decisions.

## Additional checks

Run `python -m round13.verify` to reconstruct the standardization in float64,
check source membership and verify the budgets of all new neural fits. Use
`python -m round13.export` after all reports to create
`$LP_ROOT/runs/round13/summary.csv`. The panel column distinguishes
full local fits (`single`), transfer, online normalization, full diffusion
comparisons (`external`) and matched 4,096-row comparisons (`sample`).
Use subset `all` for headline numbers. Smaller subsets are diagnostics.
The names `fixed`, `rerank` and `swap` mean Wide, Rank and the frozen
Wide-to-Mean8 substitution. Deltas are left minus right. A blank PPR
seed column denotes deterministic diffusion. The full Count result is
included in each TGB-Seq single-graph panel.

For the two social graphs, `python -m round13.host_timing Flickr YouTube`
additionally includes transfers from pinned host inputs to the GPU and
back to pinned host scores. It times Wide, Sum8 packed on the GPU during
scoring, and Sum8 with prepacked inputs. It checks equality of Sum8 logits.
Reading from disk, building histories and computing ranks remain excluded.
