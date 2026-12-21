# Endpoint age as a control for temporal weighting

This control asks how much a simple recency rule can gain with the same
frozen PPR and Sum8 scores. [Li et al., EAGLE, §3.2.3,
Eq. (11)](https://www.vldb.org/pvldb/vol18/p3396-li.pdf#page=5) add a
temporal score to a structural score, scaling the temporal term by
$\lambda(\exp(-a_u)+\exp(-a_v))$ for endpoint ages $a_u,a_v$.
The [authors’ implementation](https://github.com/TreeAI-Lab/EAGLE/blob/02dba447fa2eea4946875c41abd85008ee6491fc/link_prediction/train_hybrid.py#L173-L205)
uses batch statistics for padding and normalization. Here the endpoints
share a scale computed entirely from past events. The branches, history
handling and score combination differ from EAGLE, so report this as an
**EAGLE-inspired endpoint-age control** only.

## History and weights

For a query at time $t$, use all events with timestamps strictly below
$t$, including intervening events outside the evaluation sample.
Take each node’s latest 20 incident interactions in either direction.
Repeated neighbors count again, self-loops count once and short histories
use all available events without padding. We fix 20 for every graph and
seed, one of the neighborhood sizes in EAGLE §4.1.4.

For each node $i$ with a nonempty history $H_i(t)$ define

$$
a_i(t)=\frac{1}{|H_i(t)|}\sum_{\tau\in H_i(t)}(t-\tau),\qquad
s(t)=\frac{1}{|V_t|}\sum_{i\in V_t} a_i(t),\qquad
h_i(t)=\exp(1-a_i(t)/s(t)).
$$

$V_t$ contains all nodes seen before $t$, each counted once. An unseen
node has $h_i=0$, including when the entire history is empty. The scale
is positive whenever history exists. Changing timestamp units or the
time origin leaves the weights unchanged.

For source $u$ and candidate $v$, save the Sum8 weight

$$
q_{uv}=\tfrac12(h_u+h_v),\qquad w_{uv}=q_{uv}/(1+q_{uv}).
$$

Younger endpoints increase the temporal weight at a fixed scale. The
gate uses no labels, batch statistics or other candidates. Duplicate
positions receive identical weights. The CPU implementation groups
incident timestamps by node to compute rolling means. At each query it
updates the mean over active nodes using only arrivals strictly before
the query timestamp.

## Scoring

The `age` arm uses the saved $w$ directly. The `tuned_age` arm in
`round15/correction.py` chooses $b$ on the same grid as fixed mixing
($0,0.02,\ldots,1$), maximizing validation MRR separately for each graph
and frozen seed. Ties favor smaller $b$. For interior values it uses

$$
w_b=\frac{b w}{b w+(1-b)(1-w)}.
$$

This multiplies the temporal odds by $b/(1-b)$, with multiplier one at
$b=0.5$. At the grid endpoints use PPR or Sum8 respectively. Score each
candidate by $(1-w_b)P_{\mathrm{PPR}}+w_b P_{\mathrm{Sum8}}$ using
list-normalized branch scores, falling back to Sum8 for lists with zero
PPR mass. Candidate-specific normalization can change rankings relative
to EAGLE’s additive score.

## Reproduce

With `LP_ROOT` set to the data workspace, run from the repository root.

```bash
python -m unittest discover -v -s tests -p 'test_round15_age.py'
python -m round15.age Flickr YouTube GoogleLocal
```

Read `events.npy`, `test_rows.npy` and `test_ids.npy` from
`$LP_ROOT/runs/round7/<graph>/`. The sampled `val_rows.npy` and
`val_ids.npy` live under `$LP_ROOT/runs/round15/<graph>/`. That same
directory receives `val_age.npy` and `test_age.npy`, one float32 array
per split with 101 columns in the original order, shared by all seeds.

| Graph | Validation rows | Test rows | Mean validation weight | Mean test weight |
| --- | ---: | ---: | ---: | ---: |
| Flickr | 16,384 | 609,679 | 0.625327 | 0.624985 |
| YouTube | 16,384 | 232,865 | 0.583428 | 0.586870 |
| GoogleLocal | 16,384 | 43,546 | 0.580630 | 0.569658 |

The means cover all candidate positions before tuning. An independent
recount of the history prefix at row index `len(rows) // 2` in each file
matched all 606 sampled float32 weights exactly.
