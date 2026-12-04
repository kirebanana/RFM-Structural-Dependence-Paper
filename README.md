# Measuring Structural Reliance in Relational Foundation Models

How much do predictions change when the model sees the same sampled data but
different links between rows? We test a frozen **RT-PluRel** Relational
Transformer on four RelBench tasks across three databases. The intervention
reassigns foreign-key (FK) pointers in the model input; it does not retrain the
model or resample the database.

**[Methodology](docs/METHODOLOGY.md)** ·
**[Reproduce the experiments](docs/REPRODUCIBILITY.md)** ·
**[October results](results/final/2026-10-19/SUMMARY.md)** ·
**[November follow-up](results/followup/2026-11-24/SUMMARY.md)**

## What we did

1. **Sample and filter.** Collect a context of cells for each prediction. Hide
   the query answer and mask information unavailable at the query date. Earlier
   task examples with visible answers serve as labeled support.
2. **Rewire selected links.** Within each relation type, reassign pointers while
   preserving how many point to each parent. Full rewiring makes the maximum
   permitted changes; partial targets roughly half that maximum using complete
   cycles. The sampled cells, values and labels are held fixed.
3. **Compare predictions.** Score the original and rewired contexts with the
   same model. Measure both changes to individual scores and changes in AUROC,
   which reflects how well the scores distinguish positive from negative cases.

All four tasks have clean, partial and full comparisons at total/local cell
budgets of **48/24** and **128/64**. The F1 panels use the complete test sets;
ArXiv and Trial each use 512 fixed test queries. The October release also
contains separate controls by link type and exploratory sensitivity analysis.

## Key finding: visible support

In the F1 driver-DNF control, only the links of earlier examples with visible
answers were eligible to change. The current question still pointed to the
correct driver.

| Context / local | Visible support per query (mean) | Queries with changed links (per seed) | Clean AUROC | Support-only AUROC | Change |
|---|---:|---:|---:|---:|---:|
| 48/24 | 1.82 | 158 / 702 | 0.5613 | 0.5549 | −0.0064 |
| 128/64 | 4.88 | 390 / 702 | 0.6427 | 0.5964 | −0.0463 |

The larger setting retained more visible support and exposed more queries to
rewiring. The support-only AUROC drop was also larger. This does not isolate
the effect of support count alone: the two settings sample different cells,
and the control reassigns entire support rows, including their other fields.
Across tasks, more changed links did not consistently mean a larger AUROC drop.

## Where to start in the code

| If you want to… | Start here |
|---|---|
| Follow an experiment from input to predictions | [F1 runner](experiments/run_clean_rewire.py) for driver-DNF and qualifying top-three; [database runner](experiments/run_database_replications.py) for ArXiv and Trial |
| Find the support-only experiment | [DNF control runner](experiments/run_relation_controls.py), group `labeled_support_only` |
| See what actually changes | [Rewiring](src/rfm_structure/rewiring.py) for parent matching and cycle selection; [validation](src/rfm_structure/validation.py) for time filtering, intervention checks and exposure counts |
| Follow the model and sampler | [RT model](vendor/relational-transformer/src/rt/model.py) for attention; [native sampler](vendor/relational-transformer/rustler/src/fly.rs) for context selection |
| Check results without running the model | [October verifier](experiments/analyze_final_results.py) and [ArXiv/Trial analysis](experiments/analyze_database_replications.py) |

Use the [reproduction guide](docs/REPRODUCIBILITY.md) for setup, inference and
saved-result analysis. The [October artifact guide](results/final/2026-10-19/README.md)
explains what is saved and how to check it.

## Sources

[RelBench](https://relbench.stanford.edu/) ·
[Relational Transformer](https://arxiv.org/abs/2510.06377) ·
[PluRel](https://arxiv.org/abs/2602.04029) ·
[RT-PluRel checkpoint](https://huggingface.co/stanford-star/rt-plurel) ·
[Related work on FK rewiring](https://arxiv.org/abs/2607.07089) ·
[Third-party notices](THIRD_PARTY_NOTICES.md)
