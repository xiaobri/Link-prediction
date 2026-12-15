# Reproducing the path evidence experiments

Run commands from the code root. Use Linux x86-64 with AVX2 and F16C, Python 3.10,
a C++17 compiler with OpenMP and a CUDA GPU. The runs used a shared RTX A6000,
PyTorch 2.4.0+cu121, TF32 and fixed final weights. Allow several hundred GB for
the raw streams, candidate panels and per-query outputs. Use an empty directory
for a fresh experiment. The scripts assume the data versions and ordering below.

## Environment

```bash
set -euo pipefail
export LP_ROOT="$(mktemp -d)"
export GPU=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU" OMP_THREAD_LIMIT=4 OMP_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m pip install -r requirements.txt scikit-learn==1.7.2 huggingface_hub==0.36.2
mkdir -p "$LP_ROOT/vendor" "$LP_ROOT/data/tgb"
git clone https://github.com/shenyangHuang/TGB.git "$LP_ROOT/vendor/TGB"
git -C "$LP_ROOT/vendor/TGB" checkout 0e12151485e3a61427a783d4f39f4a19d7735f4b
git clone https://github.com/TGB-Seq/TGB-Seq.git "$LP_ROOT/vendor/TGB-Seq"
git -C "$LP_ROOT/vendor/TGB-Seq" checkout c1ee801ea4301c2f944f5b3da10cbc5310fa4f68
export PYTHONPATH="$LP_ROOT/vendor/TGB:$LP_ROOT/vendor/TGB-Seq${PYTHONPATH:+:$PYTHONPATH}"
./build.sh
./run_tests.sh
```

## Build inputs and reproduce joint training

Round numbers are module names. Rounds 4 to 6 provide imported utilities and tests.
Round 7 reads the raw TGB v2 archives and checks their SHA-256 digests. Round 8
constructs 128 history fields. Rounds 9 and 10 construct four and eight records.
Repeat counts are restored when computing metrics. Keep the validation feature
panels for label-free standardization.

```bash
for NAME in review coin flight; do
    curl -fLsS --retry 3 "https://object-arbutus.alliancecan.ca/swift/v1/14c95234f6cd4a21a47deafe20cce2a7/tgb/tgbl-${NAME}-v2.zip" -o "$LP_ROOT/data/tgb/tgbl-${NAME}-v2.zip"
    python -m round7.data "$NAME" stream val test
    for ROUND in round7 round8 round9 round10; do
        python -m "$ROUND.prepare" "$NAME" train val test
    done
    for ROUND in round7 round9 round10; do
        python -m "$ROUND.audit" "$NAME" train val test
    done
done
for ACTION in smoke train val test; do
    python -m round8.run "$ACTION"
    python -m round9.run "$ACTION"
    python -m round10.run joint "$ACTION"
done
python -m round9.report val --groups
python -m round9.report test --groups
python -m round9.stress
python -m round10.recency
python -m round10.report joint test
python -m round10.stability joint test --group neither
```

## Independent fits and matched transfer

```bash
./round11/fetch.sh
python -m round11.prepare Flickr
python -m round11.prepare YouTube
python -m round11.verify history Flickr YouTube review coin flight
./round11/run.sh
./round12/run.sh
```

For just the YouTube backbone check, run the environment commands, fetch the
social streams, prepare YouTube and run `./round12/run.sh mixer`. No TGB v2
panels are needed for that check. The original independent and transfer fits
stay reproducible with round11 alone. With those panels and models in place
the last command can also be run one stage at a time.

| Stage argument | Inputs and outputs |
|---|---|
| `matrix` | Audits eight-slot prefixes on both social graphs. Fits 20 additional single-graph and 30 transfer models via `--extra`. Checkpoints and ranks in `runs/round11` use disjoint method names. The four-slot Pooled arm always slices the first four slots. |
| `online` | Uses round8 validation and test feature panels plus timestamps. The expanded moment estimates in `runs/round12/<graph>/online.npz` precede each timestamp. Frozen round11 transfer Rank, seeds 0–4, is compared to Recency and the original ranks. Coin also tests two single-field controls. One replaces the moments of zero-based feature 33. The other retains the original source moments and only disables clipping for that field. No label, event weight, score, position selection or model update enters the estimator. |
| `timing` | Runs both single-graph seed-0 scorers on 8,192 identical GPU-resident test lists. Stores paired wall times in seconds, Pooled then Paths in the columns. Synchronizes at both timing boundaries and alternates order. Throughput excludes replay, host transfer and metrics. |
| `mixer` | Uses the pinned TGB-Seq GraphMixer on YouTube. The neighbor cache contains the last 20 strictly earlier incident ages, in integer seconds with left zero padding. Raw node and edge attributes are zero. Only identical inputs are cached during training. Evaluation also reuses deterministic embeddings. The four-slot branch augments the merge head. All three arms use the same rows, negative draws, permutations and update count per seed. |

The report commands print per-seed MRR, means, sample standard deviations and
10,000 paired seed and time-block bootstrap draws summarized by their 2.5th
and 97.5th percentiles. `fixed` denotes Wide, `rerank` denotes Rank, and
`seen_first` is a stable partition of Rank by directed history. For example,
`python -m round12.report online coin` displays all three Coin controls.
Do not reuse checkpoints if the inputs, sampling, model or schedule change.
No downloaded data, trained weights or predictions are bundled with this code.
