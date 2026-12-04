# Results

**Rewiring only the visible support examples lowered Formula 1 DNF AUROC from
0.6427 to 0.5964 at 128/64**, even though the prediction query still pointed to
the correct driver. At 48/24, the drop was much smaller.

## Main comparison: clean, partial and full

One frozen RT-PluRel checkpoint, two total/local cell budgets, and three
matching seeds per rewired condition. Values are AUROC; rewired values average
the three per-seed AUROCs. All eligible foreign-key relation types can change
under partial and full rewiring.

| Task | Test queries | Context / local | Clean | Partial | Full |
|---|---:|---:|---:|---:|---:|
| F1 driver DNF | 702 | 48/24 | 0.5613 | 0.5610 | 0.5604 |
| F1 driver DNF | 702 | 128/64 | 0.6427 | 0.5893 | 0.6143 |
| F1 qualifying top-three | 726 | 48/24 | 0.5591 | 0.5326 | 0.5393 |
| F1 qualifying top-three | 726 | 128/64 | 0.7168 | 0.6761 | 0.6629 |
| ArXiv paper citation | 512 | 48/24 | 0.6401 | 0.6207 | 0.6134 |
| ArXiv paper citation | 512 | 128/64 | 0.6920 | 0.6316 | 0.6592 |
| Trial study outcome | 512 | 48/24 | 0.5489 | 0.5357 | 0.5363 |
| Trial study outcome | 512 | 128/64 | 0.5360 | 0.5057 | 0.5140 |

At 128/64, both rewired conditions lowered AUROC on all four tasks. Full did
more damage on F1 qualifying; partial did more damage on the other three. Partial
uses whole cycles of swaps, so it changes the mix of links as well as the number.

## F1 DNF: support-only control

Only the driver links of older examples with visible answers can change.
The current query, hidden-label rows, other links and cell values stay fixed.
AUROC includes all 702 queries, even those with no changed links.

| Context / local | Visible support per query (mean) | Affected queries per seed | Changed links per seed | Support-only AUROC | Change vs. clean | 95% paired resampling interval |
|---|---:|---:|---:|---:|---:|---|
| 48/24 | 1.82 | 158/702 | 451 | 0.5549 | −0.0064 | [−0.0463, +0.0290] |
| 128/64 | 4.88 | 390/702 | 1,552 | 0.5964 | −0.0463 | [−0.0973, −0.0033] |

At 48/24, AUROC barely changed in either the main or support-only test, and the
support-only interval includes zero. At 128/64, the model actually received more
visible support and rewiring reached more queries. Rewiring support alone was
enough for a drop close to broad partial rewiring (−0.0534), with the query link
fixed. This tests the links of whole examples, including their other fields.
The two settings also sample different cells, so the comparison does not isolate
the effect of the support count.

## What the other controls add

- **Link type.** In F1 DNF, ArXiv and Trial, changing task-example links moved
  raw scores more than changing ordinary database links. It did not always
  lower AUROC more: Trial at 128/64 is a counterexample. Changed-link budgets
  differ, so this is not a ranking of individual links.
- **Cycles around the query.** Cycles that touch the query can move other rows
  as well. Cycles that exclude it can move both visible- and hidden-label rows.
  These comparisons answer a different question from the support-only control.
- **Predicting score shifts.** In the exploratory DNF analysis, adding
  context-only counts and composition to the context-and-intervention baseline
  moved date-held-out R² from 0.0995 to 0.1011.

## Evidence

- [Artifact guide](final/2026-10-19/README.md), [independent recalculations](final/2026-10-19/recalculated/SUMMARY.md),
  [F1 control analyses](final/2026-10-19/relation_analysis/SUMMARY.md), and
  [cross-database link-type controls](final/2026-10-19/cross_database_analysis/SUMMARY.md).
- The ArXiv and Trial all-relations runs reused the same 512-query panels and
  exactly replayed clean predictions from the link-type controls. The table
  reports independently recalculated AUROCs; query-level files for the
  all-relations runs are kept locally.
- ArXiv and Trial each cover one evaluation date. Resampling intervals are
  descriptive checks for the tested checkpoint and panels.

[Implementation](../docs/METHODOLOGY.md) · [Reproduction](../docs/REPRODUCIBILITY.md)
