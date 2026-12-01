# November follow-up: all-relation rewiring beyond F1

The October release used relation-specific controls on ArXiv and Trial. This
follow-up uses the same clean/partial/full comparison as F1 on the **same 512
queries per task**, with both task/example links and ordinary database links
eligible. No model was trained. Context/local budgets were 48/24 and 128/64;
matching seeds were 101, 202 and 303. The November clean predictions exactly
replayed the October clean scores at both budgets in both databases.

| Task | Context/local | Clean AUROC | Partial mean | Full mean |
|---|---:|---:|---:|---:|
| ArXiv paper-citation | 48/24 | 0.6401 | 0.6207 | 0.6134 |
| ArXiv paper-citation | 128/64 | 0.6920 | 0.6316 | 0.6592 |
| Trial study-outcome | 48/24 | 0.5489 | 0.5357 | 0.5363 |
| Trial study-outcome | 128/64 | 0.5360 | 0.5057 | 0.5140 |

Rewired results are means of per-seed AUROCs. The paired reruns used the same
checkpoint, query IDs, context fingerprints and availability masks as the
October panels; AUROC was independently recalculated from the saved predictions.
Both panels cover one evaluation date each. Neither repeats the DNF support-only
control. These are aggregate results; no new data, weights or query-level
artifacts are redistributed here.

Reproduce using `--comparison all-relations` in the
[replication workflow](../../../docs/REPRODUCIBILITY.md#frozen-cross-database-panels).
For the F1 matrices, support-only control and original cross-database relation
comparisons, see the [October release](../../final/2026-10-19/SUMMARY.md).

### How much visible support was in the DNF contexts?

The October clean exposure records count retained, non-query label cells in the
target column. Across the same 702 DNF queries, the mean was **1.82** at 48/24
and **4.88** at 128/64; the larger setting retained more support for **553 of
702** queries. In the strict support-only intervention, **158** and **390**
query contexts per seed had at least one changed link, respectively. AUROC
fell by **0.0064** and **0.0463** on the full panels. These figures show more
support and broader intervention exposure in the larger setting. The budgets
also change which data are sampled, so this does not isolate the causal effect
of the number of support examples.
