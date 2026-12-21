# Round 13 · controlled path compression

Local design note, 2026-12-21, based on de55f57. Prior results for Flickr,
YouTube, Review, Coin and Flight are known. The four additional TGB-Seq
streams were chosen before scoring this round. This is not a public
preregistration. Retain failures and reversals.

* Primary test: can one nonlinear evaluation of the mean of up to eight
  records replace eight evaluations? For n valid scaled records z, compare
  Wide = sum z + sum f(z), Sum8 = sum z + f(sum z), and Mean8 = sum z +
  n f(sum z / max(n,1)). Zero padding and the bias-free encoder guarantee
  agreement at n=0 or 1 with fixed weights. Use the same initialization,
  parameter count, training rows, optimizer and dropout stream for these
  arms. The primary contrast is Mean8 minus Wide in absolute test MRR.
  Report Sum8 and Rank separately and compare to four-slot Paths and Pooled
  and to Base. No tuning on test, no per-graph selection or ensemble.
* Diagnostic: on the same Wide weights, substitute Mean8 at inference.
  Inspect the resulting MRR difference by maximum record count over all
  candidates (0–1, 2–4, 5–8). Use only historical counts in the scorer.
  Compare recomputed Wide with saved ranks. Separately stratify by true
  target support for analysis only. Measure cached scoring throughput and
  distinguish the cost of preparing the compressed cache.
* Independent fits on TGB-Seq Flickr, YouTube, GoogleLocal, Yelp, Taobao,
  WikiLink. Official test candidates and splits, full strict time-group replay.
  Use round 11 schedule (seeds 0–4, 3,072 steps, decay after 2,304), augment
  the existing two graphs without changing their reported fits. Analyze all
  six and report the four new graphs separately. Record any data limitations.
* Transfer check: train Mean8 and Sum8 on two original TGB v2 graphs at
  a time and evaluate on the third, matched to Wide from round 11. Use the
  original 9,216 updates, decay at 6,912 and source-only standardization.
  No access to target training labels or moments. Evaluate all official
  candidates with multiplicity. Report first and repeat events separately.
* Use the original paired seed and time-block bootstrap with 10,000 draws
  as a sensitivity analysis. Keep external baselines separate from the
  matched architecture comparison. Time-decay PPR and smoothed counts use
  their own published methodology and explicit deviations, with the same
  official test rows. Prioritize Flickr and YouTube for these replications.

## Additional matched source-graph check

After seeing the two social-graph results and during transfer evaluation, add
independent Wide, Sum8 and Mean8 fits on Review, Coin and Flight. Keep 3,072
updates and the original training panels. This separates compression changes
on the same target graph under local training and held-out transfer.
It is exploratory, with no changes to the primary TGB-Seq comparison.

## Exploratory complementarity check

After the initial independent fits, test whether adding global diffusion
to a local scorer can help. Use one fixed rule on every graph. Average
the model softmax over the official list with PPR normalized over that
same list, retaining duplicates. If the total diffusion score is zero,
leave the neural ranking unchanged. Use Base and Sum8, with no fitting,
grid search or test-dependent gate. These models depend on the candidate
set and require the PPR computation. Report them separately. For large
datasets, label results on 4,096 prespecified sampled rows as such and
restrict every column in that comparison to the same rows.

## Additional transfer diagnostic

After observing graph-specific transfer deficits, repeat the frozen comparison
of Wide, Sum8 and Mean8 with the round 12 online scaler. The same precomputed
unlabeled target feature moments are used for all three models, excluding
the current timestamp. Keep all weights frozen. Report both source-only
and adapted results on every graph without selecting between them.

## Host-transfer timing check

After measuring resident scoring, include pinned CPU inputs, blocking the
timer until scores have returned. Compare Wide to Sum8 with and without a
prepacked cache. Use the two original social graphs, the same row indices
and batches, one device, six warm-ups and thirty timed passes rotating
three orders. This measures neither a graph replay nor the PPR mixture.

As a post hoc diagnostic, repeat the diffusion comparisons within each
true-destination support group. These labels are for analysis only.
